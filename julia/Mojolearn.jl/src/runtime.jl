# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# runtime.jl: THE JULIA ADAPTER'S RUNTIME over libmojolearn_core (capi/mojolearn_core.h, the interface version of the
# manifest it was generated from, ABI 11; lanes A-JULIA, A2-JULIA, A3-JULIA, W2-GEN, 2026-12-06). The
# only hand-written Julia of the package besides src/Mojolearn.jl and the optional
# SparseArrays and CategoricalArrays extensions (ext/MojolearnSparseArraysExt.jl, ext/MojolearnCategoricalArraysExt.jl). Nothing here names an
# estimator, a parameter, a default, a choice or an attribute's storage: estimators are made BY NAME from named
# values (mojolearn_estimator_new_with_handles: the core's defaults, checks, refusal texts and stages), fitted and
# called by the operation words the core gives for each method (read once when the package loads), and their
# attributes read BY NAME. The constructors and methods that call this file are generated from
# capi/mojolearn_api.json (tools/ops/adapter_templates/julia_template.py).
#
# THE RUNTIME'S DUTIES (capi/README.md "ADDING A LANGUAGE"):
#   1. load and check: __init__ (src/Mojolearn.jl) finds the library (the MOJOLEARN_* variables, else the package's
#      artifacts: `_artifact_lib_dir`), opens the two Mojo runtime libraries, then libmojolearn_core,
#      resolves every C entry ONCE into a typed Ref (`_ENTRIES`), and refuses a library of another C API version or
#      estimator schema in words;
#   2. values: a Julia value becomes one named value (`_pack!`), packed once per call;
#   3. arrays in and out AS JULIA HOLDS THEM (`_array_arg`: by pointer, or described by a mojolearn_strided); outputs
#      and attributes in the form the core presents (mojolearn_member_call_form, mojolearn_estimator_attribute_form);
#   4. errors: a nonzero return becomes a `MojolearnError` carrying the core's full text and its class word;
#   5. lifetime: the core owns the state; a model holds its handle, freed once by its finalizer or by close(model).
#
# ABI 14 (lane adapters2; docs/plans/NOT_IN_CORE_2026-12-07.md rows 1-5, 7-11, 18, 22, 28): this runtime decides
# nothing the core decides: no dtype, rank or datetime conversion, no y routing, no label map, no output or attribute
# form, no sentinel, no object rule of a digest, no grid check, no device word, no construction sequence.
#
# Cost: every public call is one or two core calls (an output's form, then the call) and the allocation of its Julia
# result; the one conversion of each array is the core's (split over the host's cores); nothing here loops over the
# data but the one loop the C library's text form needs: text labels are copied once into one packed buffer at a fit
# or a score (`_text_labels_arg`). The core sorts, encodes and decodes every label.

using Libdl
import Dates    # a DateTime X / array argument travels as int64 nanoseconds (MOJOLEARN_DTYPE_DATETIME_NS); no name
                # of Dates is brought into the package (a generated name never meets one)
import Artifacts    # where the library is by default: the package's Artifacts.toml (`_artifact_lib_dir`); no name of
                    # Artifacts is brought into the package

# ---- the header's words this runtime uses (capi/mojolearn_core.h). The ABI version check at load refuses a library
# of any other layout, so these cannot drift silently; the words the manifest carries (value kinds, inputs, outputs,
# roles, list words) are generated into constants_generated.jl.

const _DTYPE_F32 = Int64(0)
const _DTYPE_F64 = Int64(1)
const _DTYPE_I32 = Int64(2)
const _DTYPE_I64 = Int64(3)
const _DTYPE_U8 = Int64(4)
const _DTYPE_TEXT = Int64(5)
# ABI 11 (lane W2-GEN, feature 10): the further dtypes of a function's arrays and outputs, a RESULT field and a member X
# given in its own dtype (capi/mojolearn_core.h MOJOLEARN_DTYPE_*; BF16 7 has no Julia type in Base: not read here)
const _DTYPE_BF16 = Int64(7)               # a function array of a BFloat16 eltype (`_is_bf16`), passed as it is
const _DTYPE_U32 = Int64(9)
const _DTYPE_I8 = Int64(10)
const _DTYPE_C64 = Int64(11)
const _DTYPE_C128 = Int64(12)
const _DTYPE_NONE = Int64(14)              # an attribute that is Python's None (rows 0, cols 0)
const _DTYPE_DATETIME_NS = Int64(15)       # int64 nanoseconds since the Unix epoch
# lane w8-core: MOJOLEARN_DTYPE_DATETIME 20 / _TIMEDELTA 23 fields: Int64 ticks of the directory's unit word (word 14)
const _TICK_DTYPES = (Int64(20), Int64(23))
const _LAYOUT_COLUMN_MAJOR = Int64(256)
const _LAYOUT_SPARSE = Int64(1024)          # ABI 10: x is a mojolearn_sparse descriptor
# ABI 14 (lane adapters2; docs/plans/WIRE_MOVE_CONTRACT.md A2): the words of the move lanes this runtime lays out
const _LAYOUT_STRIDED = Int64(2048)         # the pointer is a mojolearn_strided descriptor (22 int64 words)
# (lane behind-c-b, E2: `_LAYOUT_Y_MATRIX`, output_form's y word of a matrix y, deleted: mojolearn_member_call_form takes
# the y descriptor itself, whose rank says it)
const _STRIDED_WORDS = 22
const _STRIDED_SWAP = Int64(1)
const _STRIDED_EPOCH_RATA_DIE = Int64(2)    # flags: DATETIME ticks from Rata Die day 0 (Julia's DateTime); the core shifts
const _DTYPE_F16 = Int64(6)
const _DTYPE_BOOL = Int64(16)
const _DTYPE_I16 = Int64(17)
const _DTYPE_U16 = Int64(18)
const _DTYPE_U64 = Int64(19)
const _DTYPE_DATETIME = Int64(20)
# (lane behind-c-b, E1: `_CLASSES_GIVEN`, mojolearn_member_fit's classes word, deleted: every fit is one
# mojolearn_member_call_named, which routes y as given)
const _CALL_FORM_DST = Int64(0)             # call_form: a dst the caller lends (MOJOLEARN_CALL_FORM_DST)
const _CALL_FORM_RESULT = Int64(1)          # call_form: no dst, the output is the RESULT's field
# ABI 15 (lane adapters-thin, THE LIST FORM): no dst, the RESULT holds one array per output of the fit (a LIST)
const _CALL_FORM_LIST = Int64(2)
# (lane behind-c-b, E2: `_CALL_FORM_KEYWORDS` deleted: mojolearn_member_call_form answers MOJOLEARN_CALL_FORM_RESULT for
# a call given keywords whose answer they size, from the keyword count it is given)
# lane behind-c-b (E4, mojolearn_function_call_form): an output absent for these values (no dst, no field), a number (its
# slot in the call's `values`)
const _CALL_FORM_NONE = Int64(4)
const _CALL_FORM_SCALAR = Int64(5)
# ABI 15 (lane adapters-thin, THE FORM OF A RESULT: mojolearn_result_form's form[1]; "@nesting" forms of its paths)
const _RESULT_FORM_VALUE = Int64(0)
const _RESULT_FORM_CSR = Int64(5)
const _RESULT_FORM_SHARED_TABLE = Int64(6)
const _RESULT_FORM_STATE = Int64(2)         # lane adopt-jl-lean (B1): mojolearn_estimator_present's state forms
const _RESULT_FORM_STATES = Int64(3)
const _RESULT_FORM_NAMED_STATES = Int64(4)
const _NESTING_TUPLE = Int64(2)
const _NESTING_MAPPING = Int64(3)           # audit core-forms: an EMPTY mapping at that path (count 0)
# lane fields-form (capi/mojolearn_core.h): the words of one field in a RESULT's directory, the form words of
# mojolearn_result_read
const _RESULT_FIELD_WORDS = 15  # (lane w8-core: word 14 the time unit word of a DATETIME / TIMEDELTA field)
const _RESULT_READ_WORDS = 8
const _DTYPE_ESTIMATOR = Int64(13)          # a handle the caller GAVE (B3 / B4 / B1 param answers): `_Given`
# MOJOLEARN_ARRAY_INOUT (x_dtype): the caller's own float32 X, by pointer and writable (the core decides copy=False)
const _ARRAY_INOUT = Int64(512)
# lane w687 (L4; ABI 17): a RESULT field on the device (a run's core-allocated output) and THE DIRECT DLPACK FORM (the
# managed tensor's address where an estimator's or model's array goes; the core describes it)
const _LAYOUT_DEVICE = Int64(16384)
const _LAYOUT_DLPACK = Int64(32768)
const _DLPACK_VERSIONED = Int64(1)
const _OP_TRANSFORM = Int64(9)
const _OP_INVERSE_TRANSFORM = Int64(10)
const _COLS_ZERO_WIDTH = Int64(-2)          # parity-api: a rows x 0 RESULT field ((n, 0)), not a vector
# adapters3 (wire6 W6-2, the per-call notice channel): or-ed into a call's flags (MOJOLEARN_CALL_NOTICES, bit 61); rc
# MOJOLEARN_NOTICED is success with warnings left on the state, raised with @warn (`_warn_notices`) after the call
const _CALL_NOTICES = Int64(1) << 61
const _NOTICED = Int64(3)
# THE KEPT FORMS (lane predict-cache, Andrew 2026-12-11; the model is Go's `presentedForm`, audit adopt-go-cpp): a PLAIN
# call (an op that changes no state: predict, predict_proba, decision, score, transform, inverse_transform, predict_std,
# score_samples, names; no query word) keeps its presented form on the model (`_kept_form`) while no call that may
# change a state has run since (`_FORM_GENERATION`: a fit, a partial step, any other op, any call with a query word,
# set_params!, set_attribute!, a function call, which may fit the models it is given; process-wide, since a nested state
# another model holds may be fitted through that one). Every method that changes its state outside a fit carries a
# query word (a decode session's step / decode / forward / sync_state / close, a layer verb: core/schema/*.json), so a
# plain call never changes its own form. A kept form's call passes MOJOLEARN_CALL_CHECK_DST (bit 60): the core sizes
# the answer inside the one call and refuses a dst of other extents before anything is written.
const _CALL_CHECK_DST = Int64(1) << 60
const _CALL_KEEP_FORM = Int64(1) << 59
struct _StaleForm <: Exception end
const _QUERY_MASK = Int64(65535)
# (_PLAIN_OPS is the manifest's ops_keep_state, generated into constants_generated.jl; was a fixed list here)
@inline _plain_call(op::Int64, flags::Int64) = (flags & _QUERY_MASK) == 0 && op in _PLAIN_OPS
# AUDIT predict-cache, THE RULE: a kept form is valid while BOTH counts are the ones it was asked at: the model's OWN
# count (`form_own`, bumped under its state lock by its own fit, partial step, other op, query call, set_params! and
# set_attribute!: `_own_changed!`) and this process-wide one, bumped only by a function call (which may fit the models it
# is given). Nothing else reaches a state through another model: a meta-estimator CLONES the nested models it is given
# when it is made (capi/mojolearn_core.h MOJOLEARN_VALUE_ESTIMATOR) and the states an attribute hands back are new
# states. So a serving loop predicting on one model keeps its forms while another model fits on another thread.
const _FORM_GENERATION = Threads.Atomic{UInt64}(0)
_state_may_change() = (Threads.atomic_add!(_FORM_GENERATION, UInt64(1)); nothing)
_own_changed!(@nospecialize(m)) = (m isa Estimator && (m.form_own += UInt64(1)); nothing)
const _FORM_SLOTS = 8                       # the forms a model keeps (its few plain methods at their few X shapes)
# `rc` of a call made with _CALL_NOTICES: true when it left warnings, else checked as every rc (raising its refusal)
_noticed_rc(what::String, rc::Int64) = rc == _NOTICED ? true : (_check(what, rc); false)
const _PRESENT_STATE = Int64(6)
const _PRESENT_STATES = Int64(7)
const _VALUE_TREE = Int64(16)
const _TREE_LIST = Int64(20)
const _TREE_TUPLE = Int64(21)
const _TREE_DICT = Int64(22)
const _TREE_ARRAY = Int64(23)
# ABI 15 (lane adapters-thin, K5): digest's TREE leaves for any value (bytes, a big integer, an object, any other)
const _TREE_BYTES = Int64(24)
const _TREE_BIGINT = Int64(25)
const _TREE_RECORD = Int64(26)
const _TREE_OTHER = Int64(27)
const _TREE_TENSOR = Int64(28)   # (lane w885) a session's tensor inside a nested value
# (lane del-g2: MOJOLEARN_VALUE_BASE1 is no longer sent: explicit folds and model[i]'s index are shifted by the call's
# base in the core, core12; `_VALUE_BASE1` deleted)
# (Deleted, lane core-asks item 4: `_VALUE_BOOLS`, MOJOLEARN_VALUE_BOOLS; a Bool vector goes UNTYPED and described, the
# core makes it a mask where the parameter takes one.)
# lane core-asks (items 2, 4): capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED, or-ed into a value whose reading the
# parameter's stated type decides (a Bool vector, one text): the core's one rule, for every value
const _VALUE_UNTYPED = Int64(1024)
# ABI 11 value kinds (capi/mojolearn_core.h MOJOLEARN_VALUE_DATETIMES / _CALLABLE): read here by their header words, so a
# constants file generated before they were in the manifest still packs them
const _VALUE_DATETIMES = Int64(13)
const _VALUE_CALLABLE = Int64(14)
const _OP_FIT = Int64(3)
const _OP_PARTIAL_FIT = Int64(11)
const _CAN_NOTICES = Int64(134217728)
const _OUTPUT_KIND_SCALAR = Int64(0)
const _OUTPUT_KIND_ARRAY = Int64(1)
const _RANK_MAX = 8
const _TEXT_FIRST = 64                      # a text entry's first buffer; a longer text costs one more call
const _DEVICE_GPU = Int64(0)
const _DEVICE_DEFAULT = Int64(2)
const _MODE_FAST = Int64(0)
# (lane behind-c-b, E2: `_X_STEPS_SHIFT` and `_SIZE_FIT_OUTPUT`, the sizing ask's words, deleted: mojolearn_member_call_form
# reads a rank-3 X's steps from its descriptor and takes a fit output's ask as op FIT with the output in the query field)
const _X_FORM_WORDS = 17                    # MOJOLEARN_X_FORM_WORDS: mojolearn_member_call_form's form (ABI 15)
const _SPARSE_CSR = Int64(1)
const _SPARSE_CSC = Int64(2)
const _SPARSE_ONE_BASED = Int64(1)
# ABI 15 (MOJOLEARN_SPARSE_COUNTED): the descriptor carries its arrays' element counts in three words after the twelve
# (`_Sparse`'s last three fields); the core refuses a short array in words before reading it
const _SPARSE_COUNTED = Int64(8)
# lane core12 (MOJOLEARN_SPARSE_STRIDED_PARTS): the three parts given as rank-1 strided descriptors (any dtype or
# layout; the core admits each once). Used by the SparseArrays extension for parts of another eltype (lane del-g2)
const _SPARSE_STRIDED_PARTS = Int64(16)
# (the vendor words are the manifest's vendor_codes, generated into constants_generated.jl `_VENDOR_WORDS`; was a fixed
# tuple `_VENDORS` here)
# (the Python warning class of each notice category is the manifest's notice_categories, generated into
# constants_generated.jl `_NOTICE_CATEGORIES`; was a fixed tuple here)
# ABI 15 (lane forms-c; capi/mojolearn_core.h "A TABLE X"): the table X's words (`_table_arg`)
const _X_TABLE = Int64(8192)                # x_dtype: x is a mojolearn_table (6 words) of mojolearn_column pieces
const _TABLE_WORDS = 6
const _COLUMN_WORDS = 12
const _COLUMN_NUMBERS = Int64(1)            # data: a rank-1 mojolearn_strided
const _COLUMN_CELLS = Int64(2)              # data: uint8 tags; aux: int64 words; text + offsets: the text cells
const _COLUMN_ARROW = Int64(4)              # lane interchange: data an ArrowArray *, aux its ArrowSchema *
const _COLUMN_CODES = Int64(5)              # data: a mojolearn_strided of codes; aux: `count` category pieces
const _COLUMN_ONE_BASED = Int64(1)          # a CODES piece's flags: code c is category c - 1, 0 missing
const _CELL_NONE = UInt8(0)                 # `nothing`: the missing category, not a number
const _CELL_INTEGER = UInt8(1)              # an integer or Bool: its Int64 value in the word
const _CELL_REAL = UInt8(2)                 # a float: its Float64 bits in the word
const _CELL_TEXT = UInt8(3)                 # text: its UTF-8 bytes (as the String holds them)
const _CELL_NA = UInt8(4)                   # `missing`: the missing category, NaN as a number
const _CELL_WIDE = UInt8(5)                 # an unsigned integer at or above 2^63: its own UInt64 bits in the word
const _CELL_OVERFLOW = UInt8(6)             # an integer outside the 64-bit range (refused in words)
const _CELL_OTHER = UInt8(8)                # any other value (refused in words)

# ---- the C entries: one typed Ref each, filled ONCE by `_load_library` (Libdl.dlsym); every call goes through its
# pointer (`ccall(_fp_x[], ...)`), never a lookup by name.

const _fp_core_abi_version = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_core_schema_hash = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_core_column = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_free = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_capabilities = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_digest = Ref{Ptr{Cvoid}}(C_NULL)
# (lane behind-c-b, E1: `_fp_member_fit` and `_fp_member_call` deleted: every fit, partial step and call is ONE
# mojolearn_member_call_named)
const _fp_member_call_named = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_method = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_new_with_handles = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_set_params = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_get_param = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_notice = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_find = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_describe = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_output = Ref{Ptr{Cvoid}}(C_NULL)
# lane behind-c-b (E4): a function's outputs sized and formed for the call's arrays in one call (was
# mojolearn_function_outputs, then mojolearn_function_output_dtypes, then the per-output dst rule here)
const _fp_function_call_form = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_call = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_get = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_shape = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_free = Ref{Ptr{Cvoid}}(C_NULL)
# lane fields-form: a whole RESULT (form words, its fields' and form fields' directory) in one call
const _fp_result_read = Ref{Ptr{Cvoid}}(C_NULL)
# lane interchange (header "DLPACK AND THE ARROW C DATA INTERFACE"): a DLPack tensor's deleter and Arrow's releases
# called once (lane w691: the describe entry deleted, ABI 17: a DLPackOwner goes as itself)
const _fp_dlpack_free = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_dlpack_lend = Ref{Ptr{Cvoid}}(C_NULL)  # lane w691: a Julia array lent as a CPU DLPack tensor (`dlpack_lend`)
const _fp_sparse_write = Ref{Ptr{Cvoid}}(C_NULL)  # lane w712: a sparse answer in SparseMatrixCSC's form (`_sparse_write`)
const _fp_arrow_release = Ref{Ptr{Cvoid}}(C_NULL)
# lane w687 (L4): a RESULT field on the device handed out as a DLPack tensor
const _fp_result_dlpack = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 10
const _fp_core_version = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_training_digest = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_used = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_save = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_load = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_format = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 14 (lane wire5-gen, docs/plans/WIRE_MOVE_CONTRACT.md A1): the state blob, the class-checked load, the device word
const _fp_state_save = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_state_load = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_load_as = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_device_word = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_clone = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 14 (lane adapters2): the one-call construction and the presented form of an attribute
const _fp_estimator_new_with_block = Ref{Ptr{Cvoid}}(C_NULL)
# lane behind-c-b (E2): the form of the coming call, asked with the call's own arguments (was mojolearn_member_output_form
# or, for a method stating an x form, mojolearn_member_output_form_x, chosen here)
const _fp_member_call_form = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute_form = Ref{Ptr{Cvoid}}(C_NULL)
# audit adopt-jl-lean: a DENSE array attribute read in one copy into its Julia Array (`_dense`)
const _fp_estimator_attribute = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute_shape_n = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_result =Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_get_param_items = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 15 (wave 3, lane parity-wiring): a DATETIMES parameter in Julia's own tick (ms from Rata Die day 0)
const _fp_estimator_get_param_times = Ref{Ptr{Cvoid}}(C_NULL)
# lane thin8-g2: get_params' shape as the core decides it, and a nested value read back whole (core8 g2 #6)
const _fp_estimator_get_param_shape = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_get_param_tree = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_index_base = Ref{Ptr{Cvoid}}(C_NULL)  # lane wiring-core (ABI 15): a state's index base
const _fp_estimator_set_attribute = Ref{Ptr{Cvoid}}(C_NULL)  # lane thin9-g2: assign a fitted attribute
const _fp_estimator_new_framework = Ref{Ptr{Cvoid}}(C_NULL)  # lane thin9-g2: a model from a framework's description
# ABI 11 (decision (m)): the class of a state the core made (by name, loaded, cloned, minted by a fit)
const _fp_estimator_class = Ref{Ptr{Cvoid}}(C_NULL)
# lane core12 (lane del-g2): the words of a call on a closed model of a class (read on the refusal path only)
const _fp_estimator_closed_text = Ref{Ptr{Cvoid}}(C_NULL)
# lane adopt-jl-lean (core-forms B1 / B4, behind-c B8): every attribute answer, get_params whole, a refusal's parts
# lane fields-form: each of the two with its RESULT's read, ONE call
const _fp_estimator_present_read = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_get_params_read = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_core_last_error_result = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 11 (THE ONE LIST row 2): the warnings a function's or a method's RESULT carries
const _fp_result_notice = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_notice_details = Ref{Ptr{Cvoid}}(C_NULL)
# THE KEY SEGMENTS, decoded by the core for every adapter (`_key`)
const _fp_result_key = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 12 (lane CORE-VERIFY): the verify inside the core (its report and coverage are RESULT handles)
const _fp_verify_run = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_verify_coverage = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_verify_find = Ref{Ptr{Cvoid}}(C_NULL)  # (one verify test by name: mojolearn_verify's optional `test`)

const _ENTRIES = (
    :mojolearn_core_abi_version => _fp_core_abi_version,
    :mojolearn_core_schema_hash => _fp_core_schema_hash,
    :mojolearn_core_column => _fp_core_column,
    :mojolearn_member_free => _fp_member_free,
    :mojolearn_member_capabilities => _fp_member_capabilities,
    :mojolearn_member_digest => _fp_member_digest,
    :mojolearn_member_call_named => _fp_member_call_named,
    :mojolearn_member_call_form => _fp_member_call_form,
    :mojolearn_estimator_method => _fp_estimator_method,
    :mojolearn_estimator_attribute_form => _fp_estimator_attribute_form,
    :mojolearn_estimator_attribute => _fp_estimator_attribute,
    :mojolearn_estimator_attribute_shape_n => _fp_estimator_attribute_shape_n,
    :mojolearn_estimator_new_with_handles => _fp_estimator_new_with_handles,
    :mojolearn_estimator_new_with_block => _fp_estimator_new_with_block,
    :mojolearn_estimator_set_params => _fp_estimator_set_params,
    :mojolearn_estimator_get_param => _fp_estimator_get_param,
    :mojolearn_estimator_notice => _fp_estimator_notice,
    :mojolearn_function_find => _fp_function_find,
    :mojolearn_function_describe => _fp_function_describe,
    :mojolearn_function_output => _fp_function_output,
    :mojolearn_function_call_form => _fp_function_call_form,
    :mojolearn_function_call => _fp_function_call,
    :mojolearn_result_get => _fp_result_get,
    :mojolearn_result_shape => _fp_result_shape,
    :mojolearn_result_free => _fp_result_free,
    :mojolearn_result_read => _fp_result_read,
    :mojolearn_dlpack_free => _fp_dlpack_free,
    :mojolearn_dlpack_lend => _fp_dlpack_lend,
    :mojolearn_sparse_write => _fp_sparse_write,
    :mojolearn_arrow_release => _fp_arrow_release,
    :mojolearn_result_dlpack => _fp_result_dlpack,
    :mojolearn_core_version => _fp_core_version,
    :mojolearn_member_training_digest => _fp_member_training_digest,
    :mojolearn_member_used => _fp_member_used,
    :mojolearn_model_save => _fp_model_save,
    :mojolearn_model_load => _fp_model_load,
    :mojolearn_model_format => _fp_model_format,
    :mojolearn_state_save => _fp_state_save,
    :mojolearn_state_load => _fp_state_load,
    :mojolearn_model_load_as => _fp_model_load_as,
    :mojolearn_device_word => _fp_device_word,
    :mojolearn_estimator_clone => _fp_estimator_clone,
    :mojolearn_estimator_result => _fp_estimator_result,
    :mojolearn_estimator_get_param_items => _fp_estimator_get_param_items,
    :mojolearn_estimator_get_param_times => _fp_estimator_get_param_times,
    :mojolearn_estimator_get_param_shape => _fp_estimator_get_param_shape,
    :mojolearn_estimator_get_param_tree => _fp_estimator_get_param_tree,
    :mojolearn_estimator_index_base => _fp_estimator_index_base,
    :mojolearn_estimator_set_attribute => _fp_estimator_set_attribute,
    :mojolearn_estimator_new_framework => _fp_estimator_new_framework,
    :mojolearn_estimator_class => _fp_estimator_class,
    :mojolearn_estimator_closed_text => _fp_estimator_closed_text,
    :mojolearn_estimator_present_read => _fp_estimator_present_read,
    :mojolearn_estimator_get_params_read => _fp_estimator_get_params_read,
    :mojolearn_core_last_error_result => _fp_core_last_error_result,
    :mojolearn_result_notice => _fp_result_notice,
    :mojolearn_notice_details => _fp_notice_details,
    :mojolearn_result_key => _fp_result_key,
    :mojolearn_verify_run => _fp_verify_run,
    :mojolearn_verify_coverage => _fp_verify_coverage,
    :mojolearn_verify_find => _fp_verify_find,
)

const _LIB = Ref{Ptr{Cvoid}}(C_NULL)
const _RUNTIME_LIBS = Ptr{Cvoid}[]
# the process this package was loaded in: a model carries it, so a model deserialized into another process (whose
# handle means nothing there) is refused in words instead of reaching the core's table
const _SESSION = Ref{UInt64}(0)
const _COLUMN = Ref((device = :cpu, vendor = :cpu, numeric_mode = :identical))
# THREADS (capi/mojolearn_core.h "THREADS", ABI 10), entry by entry, and what this runtime does for each:
#   - schema and function-description reads (mojolearn_estimator_method / _attribute_info / _describe,
#     mojolearn_function_find / _describe / _output), the column, the version, mojolearn_model_format, the last error:
#     any thread, any time: no lock;
#   - CONSTRUCTION and FREE (mojolearn_estimator_new_with_handles, mojolearn_member_free): any thread at once (the
#     core's state table takes its own lock): no lock, so a finalizer frees at once and never waits;
#   - the PROCESS-WIDE LOCK is the core's (core/process_lock.mojo): the core takes it itself for every call naming a
#     state of a kind without MOJOLEARN_GIL_FREE, every function call, every load, a meta-estimator's construction and
#     the verify. This runtime takes no process-wide lock and decides nothing about it;
#   - ONE STATE FROM ONE THREAD AT A TIME (the header: "the caller's to prevent (a mutex per state handle in the
#     adapter)"): every call that names a model's state holds the model's own lock (`state_lock`), once per public
#     call, so two tasks on one model wait for each other and different models run at once; close(model) takes the
#     same lock as a call (it waits for a call in flight); a finalizer takes none (it runs on an unreachable model);
#   - RESULT reads and frees: any thread (a result is read and freed by the call that made it);
#   - LEFT TO THE CALLER (documented): a nested model is not freed or fitted by another task while a construction reads
#     it (the header's words for a nested handle).
# Set by an atexit hook (__init__): Julia runs its atexit hooks, then every pending finalizer, then the C exit (the
# libraries' own teardown). A finalizer at exit frees nothing: the process ends and takes the core's table with it, and
# no C call is made into a runtime that may be shutting down.
const _EXITING = Ref(false)

# (the MOJOLEARN_LIB_NAME pattern `_LIB_NAME` is deleted: the selector refuses a name that is no installed library,
# naming the installed ones, adapters/select/mojolearn_select.c `sel_choose` rule 1)

function _load_error(why::AbstractString)
    error("Mojolearn: $why. The package loads the native library Pkg installed with it (its Artifacts.toml: " *
          "`import Pkg; Pkg.instantiate()` installs a missing one). To load a library of your own instead, set " *
          "MOJOLEARN_LIB_DIR (the directory of libmojolearn_core) and MOJOLEARN_RUNTIME_LIB_DIR (the directory of " *
          "libKGENCompilerRTShared and libAsyncRTMojoBindings: the same directory for a released library, " *
          "<repo>/.pixi/envs/default/lib for a build of a checkout); MOJOLEARN_LIB_NAME " *
          "(mojolearn_core_<target>_<identical|fast>) chooses a column or the fast mode yourself. See the package README")
end

# THE LIBRARY BY DEFAULT: THE PACKAGE'S ARTIFACTS (Artifacts.toml, written at the release by tools/ops/julia_artifacts.jl
# from the release's native archives, tools/ops/native_archive.py `archive`: the exact library bytes of the release's wheels).
# Pkg installs them with the package, for the platform it runs on: `mojolearn` (macOS arm64: the CPU and Metal
# libraries; Linux x86-64: the CPU library), and on Linux x86-64 `mojolearn_nvidia` / `mojolearn_amd` only where the
# NVIDIA driver / the AMD kernel driver is present (.pkg/select_artifacts.jl). Each holds the archive's one directory
# mojolearn-<version>/ with lib/ (the libraries, their runtime libraries, columns.json, libmojolearn_select). Nothing is
# downloaded or compiled here: the package reads what Pkg installed. Read ONCE, at load.
const _CORE_ARTIFACT = "mojolearn"
const _GPU_ARTIFACTS = ("mojolearn_nvidia", "mojolearn_amd")
# the directory the library was loaded from (the install check prints it)
const _LIB_DIR = Ref("")

# the lib/ of artifact NAME of this platform: `nothing` when the release built none for it, "" when Pkg did not install
# it (a GPU archive whose driver is absent)
function _artifact_lib(toml::String, name::String)
    meta = Artifacts.artifact_meta(name, toml)
    meta === nothing && return nothing
    hash = Base.SHA1(meta["git-tree-sha1"]::String)
    Artifacts.artifact_exists(hash) || return ""
    root = Artifacts.artifact_path(hash)
    tops = filter(d -> startswith(d, "mojolearn-") && isdir(joinpath(root, d)), readdir(root))
    length(tops) == 1 || _load_error("the artifact $name ($root) does not hold one mojolearn-<version> directory " *
                                     "(it holds $(join(readdir(root), ", ")))")
    return joinpath(root, only(tops), "lib")
end

# Called from __init__ (`_load_library`), never at the top level: no artifact path is written into the precompiled
# image, so an artifact reinstalled or a depot moved is found again at the next load. Windows, Intel macOS and Linux
# with musl or on Arm have no artifact: the release builds none, and the refusal below names what it builds.
function _artifact_lib_dir()
    # pkgdir is nothing while a precompiled package is being loaded on Julia 1.11 (its origin is recorded after __init__):
    # then the directory above this file's
    toml = joinpath(something(pkgdir(@__MODULE__), dirname(@__DIR__)), "Artifacts.toml")
    isfile(toml) || _load_error("this copy of the package has no Artifacts.toml (a release writes it; a checkout " *
                                "between releases may have none) and MOJOLEARN_LIB_DIR is not set")
    core = _artifact_lib(toml, _CORE_ARTIFACT)
    core === nothing && _load_error("the release has no Mojolearn library for this platform " *
                                    "($(Base.BinaryPlatforms.triplet(Base.BinaryPlatforms.HostPlatform()))): it builds " *
                                    "macOS arm64 and Linux x86-64 (glibc)")
    isempty(core) && _load_error("the library artifact `$_CORE_ARTIFACT` of this platform is not installed")
    gpus = String[]
    for name in _GPU_ARTIFACTS
        dir = _artifact_lib(toml, name)
        dir === nothing || isempty(dir) || push!(gpus, dir)
    end
    isempty(gpus) && return core
    # the packaged models the verify runs sit beside the core artifact's lib/ (<lib>/../models, where the library
    # looks); a joined directory of links has none beside it, so the library is told where they are, unless you
    # named a directory yourself
    models = joinpath(dirname(core), "models")
    isdir(models) && !haskey(ENV, "MOJOLEARN_MODELS_DIR") && (ENV["MOJOLEARN_MODELS_DIR"] = models)
    return _joined_lib_dir(core, gpus)
end

# THE GPU ARCHIVES UNPACKED OVER THE CORE ONE. A GPU archive holds its own libraries only and is made to be unpacked
# over the core archive's lib/: the selector (adapters/select/mojolearn_select.c) reads ONE directory's columns.json and
# skips a listed library whose file is not there, and a GPU library finds the runtime libraries it shares with the core
# in its own directory (RUNPATH $ORIGIN). Pkg keeps every artifact in its own read-only directory, so the package makes,
# once per set of installed artifacts (the directory is named by their tree hashes), one directory of links to the
# files of all of them, the core's first (in the depot's scratch spaces, where Scratch.jl puts a package's; a depot
# that cannot be written takes a temporary one for this session), and loads from it. Paid once at load, only on a
# machine where Pkg installed a GPU archive.
function _joined_lib_dir(core::String, gpus::Vector{String})
    dirs = [core; gpus]
    key = join((basename(dirname(dirname(d))) for d in dirs), "-")   # <depot>/artifacts/<tree hash>/mojolearn-<v>/lib
    uuid = string(Base.PkgId(@__MODULE__).uuid)
    dest = joinpath(first(DEPOT_PATH), "scratchspaces", uuid, "lib-" * key)
    isfile(joinpath(dest, "columns.json")) && return dest
    try
        mkpath(dirname(dest))
        tmp = mktempdir(dirname(dest); prefix = "lib-", cleanup = false)
        foreach(d -> _link_files!(tmp, d), dirs)
        try
            mv(tmp, dest)
        catch
            rm(tmp; recursive = true, force = true)
            isfile(joinpath(dest, "columns.json")) || rethrow()   # else another process made it first
        end
        return dest
    catch err
        tmp = mktempdir()                                         # removed when the session ends
        foreach(d -> _link_files!(tmp, d), dirs)
        @debug "Mojolearn: the depot's scratch space cannot be written; the libraries are linked in $tmp" err
        return tmp
    end
end

# links in DST to every file under SRC, directories made as directories; a name already there (the core's) is kept.
# A HARD link where the file system allows it (the depot's artifacts and scratch spaces are one file system): the
# library opened is then the file itself in this directory, so a GPU library's RUNPATH $ORIGIN is this directory
# whatever the loader does with symbolic links; a symbolic link otherwise (another file system, a session temporary
# directory). No copy: the libraries are large and read only.
function _link_files!(dst::String, src::String)
    for f in readdir(src)
        s, d = joinpath(src, f), joinpath(dst, f)
        if isdir(s) && !islink(s)
            isdir(d) || mkpath(d)
            _link_files!(d, s)
        elseif !ispath(d) && !islink(d)
            try
                Base.Filesystem.hardlink(s, d)
            catch
                symlink(s, d)
            end
        end
    end
    return nothing
end

# RTLD_NOW | RTLD_LOCAL: the flags the known-good loaders use for the same libraries (R's dyn.load of the package's
# shared object and of the core library, local = TRUE, now = TRUE, r/mojolearn/R/library.R; CPython's extension
# import). Not GLOBAL: the
# core's symbols are reached only through dlsym on its own handle, and a global Mojo runtime could interpose symbols
# into libraries Julia loads later. Not Julia's default RTLD_DEEPBIND either (R and the C smoke bind normally).
function _dlopen(path::AbstractString)
    try
        return Libdl.dlopen(path, Libdl.RTLD_NOW | Libdl.RTLD_LOCAL)
    catch err
        _load_error("cannot open $path: $(sprint(showerror, err))")
    end
end

# THE LOAD ORDER. libmojolearn_core names its two Mojo runtime libraries as @rpath/libKGENCompilerRTShared and
# @rpath/libAsyncRTMojoBindings (r/README.md). R resolves them through the two rpaths configure writes into the
# package's shared object; a Julia process has no rpath of ours, so the runtime libraries are opened FIRST by full
# path, libKGENCompilerRTShared before libAsyncRTMojoBindings (which links it), and the core's @rpath / DT_NEEDED
# entries then match the images already loaded (dyld by install name, glibc by SONAME), as Julia's own JLL packages
# load their dependencies. Then the core library of the chosen column, and every C entry resolved once.
# WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
# MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU library; else
# an error), reached through libmojolearn_select in MOJOLEARN_LIB_DIR (tools/ops/capi_build.sh builds it beside the
# core libraries with the columns.json it reads). Once, at load.
function _choose_library(libdir::AbstractString, explicit::AbstractString)
    path = joinpath(libdir, "libmojolearn_select." * Libdl.dlext)
    isfile(path) || return isempty(explicit) ? "mojolearn_core" : explicit
    sel = _dlopen(path)
    fn = Libdl.dlsym(sel, :mojolearn_select_library)
    out = zeros(UInt8, 4096)
    rc = ccall(fn, Int64, (Cstring, Cstring, Ptr{UInt8}, Int64), libdir, explicit, out, length(out))
    text = GC.@preserve out unsafe_string(pointer(out))
    rc == 0 || error(text)
    # the message of a fall-back to the CPU library (a Mac whose Metal cannot run the installed Metal library)
    if ccall(Libdl.dlsym(sel, :mojolearn_select_note), Int64, (Ptr{UInt8}, Int64), out, length(out)) != 0
        note = GC.@preserve out unsafe_string(pointer(out))
        @warn note
    end
    return text
end

function _load_library()
    _LIB[] == C_NULL || return nothing
    libdir = get(ENV, "MOJOLEARN_LIB_DIR", "")
    rtdir = get(ENV, "MOJOLEARN_RUNTIME_LIB_DIR", "")
    explicit = get(ENV, "MOJOLEARN_LIB_NAME", "")
    # the variables win (a development build, the forms test's stand-in library); neither set: the package's artifacts,
    # whose lib/ holds the runtime libraries beside the core ones (one directory for both)
    if isempty(libdir) && isempty(rtdir)
        libdir = rtdir = _artifact_lib_dir()
    end
    isempty(libdir) && _load_error("MOJOLEARN_RUNTIME_LIB_DIR is set but MOJOLEARN_LIB_DIR is not")
    isempty(rtdir) && _load_error("MOJOLEARN_LIB_DIR is set but MOJOLEARN_RUNTIME_LIB_DIR is not")
    _LIB_DIR[] = libdir
    name = _choose_library(libdir, explicit)
    for rt in ("libKGENCompilerRTShared", "libAsyncRTMojoBindings")
        path = joinpath(rtdir, rt * "." * Libdl.dlext)
        isfile(path) || _load_error("no $rt.$(Libdl.dlext) in MOJOLEARN_RUNTIME_LIB_DIR ($rtdir)")
        push!(_RUNTIME_LIBS, _dlopen(path))
    end
    path = joinpath(libdir, "lib" * name * "." * Libdl.dlext)
    isfile(path) || _load_error("no lib$name.$(Libdl.dlext) in MOJOLEARN_LIB_DIR ($libdir)")
    lib = _dlopen(path)
    for (sym, ref) in _ENTRIES
        p = Libdl.dlsym(lib, sym; throw_error = false)
        p === nothing && _load_error("lib$name has no $sym: it is not a C API version $_ABI_VERSION library")
        ref[] = p
    end
    _LIB[] = lib
    return nothing
end

function _check_library()
    abi = ccall(_fp_core_abi_version[], Int64, ())
    abi == _ABI_VERSION || error("Mojolearn: libmojolearn_core has C API version $abi but this package was " *
                                 "generated for version $_ABI_VERSION: regenerate it (python3 " *
                                 "tools/ops/gen_adapters.py --lang julia) from the checkout the library was built from")
    hash = ccall(_fp_core_schema_hash[], Int64, ())
    hash == SCHEMA_HASH || error("Mojolearn: libmojolearn_core was built from estimator schema $hash but this " *
                                 "package was generated from schema $SCHEMA_HASH: rebuild the library and regenerate " *
                                 "the package (python3 tools/ops/gen_adapters.py --lang julia) from one checkout")
    return nothing
end

# ---- errors

"""
    MojolearnError <: Exception

A refusal of the Mojolearn core: `kind` is the Python-style class word its text starts with (`:ValueError`,
`:TypeError`, `:AttributeError`, `:NotImplementedError`, ...), `text` the core's message, which `showerror` prints,
and `fields` the named values the refusal carries besides it (an import refusal's `source`, the path it was given),
also read as properties: `e.source`. `code` is what the refusal is, for a program: the core's stable identifier
(`"INVALID_ARGUMENT"`, `"NOT_FITTED"`, ...); `e.operation`, `e.argument`, `e.reason`, `e.supported` and `e.see` say more
of a refusal of the core, `""` where it states none. `problems`: an import refused construct by construct, each construct as
`(name, op, why)` in graph order (`op` is `nothing` for a value); empty for any other refusal.
"""
struct MojolearnError <: Exception
    kind::Symbol
    text::String
    fields::Dict{String,String}
    problems::Vector{Tuple{String,Union{Nothing,String},String}}
end
MojolearnError(kind::Symbol, text::AbstractString) =
    MojolearnError(kind, String(text), Dict{String,String}(), Tuple{String,Union{Nothing,String},String}[])
# (a method's or function's refusal before the package's load resolved it)
const _NOT_LOADED = MojolearnError(:Error, "mojolearn: the package is not loaded")
Base.showerror(io::IO, e::MojolearnError) = print(io, e.text)
function Base.getproperty(e::MojolearnError, s::Symbol)
    (s === :kind || s === :text || s === :fields || s === :problems) && return getfield(e, s)
    f = getfield(e, :fields)
    if s === :code
        own = get(f, "error", "")
        return isempty(own) ? get(_ERROR_KINDS, getfield(e, :kind), "INTERNAL") : own
    end
    haskey(f, String(s)) || throw(ArgumentError("this refusal carries no field $s"))
    return f[String(s)]
end
Base.propertynames(e::MojolearnError, private::Bool = false) =
    (:kind, :text, :code, :fields, :problems, (Symbol(k) for k in keys(getfield(e, :fields)))...)

# (lane adopt-jl-lean, behind-c B8: `_refusal_fields`, the parse of a refusal's "@<name>" and "@problem" lines, is
# deleted: the core answers them, `_core_error`)

# (lane adopt-jl-lean, behind-c B8 / B8b: `_error_kind`, the class word read off a refusal's text, is deleted: the
# core answers it as "kind")

# (lane adopt-jl-lean, behind-c B8: `_core_text`, the refusal's text read for the parse here, is deleted: `_core_error`
# reads the core's parse)

# THE REFUSAL AS THE CORE PARSED IT (lane adopt-jl-lean, behind-c B8: mojolearn_core_last_error_result; was the parse of
# the text here, `MojolearnError(text)` / `_refusal_fields` / `_error_kind`): the calling thread's last refusal as a
# RESULT ("kind" the class word, "message" the text before its field lines, "text", one field per "@<name>" line,
# "problems" a LIST of (name, op, why) TUPLEs), read by the one nested reader and freed. Called right after the failing
# call, in the same task with no yield in between, so on the same thread; finalizers are held off while the RESULT is
# asked (a finalizer's mojolearn_member_free on this thread could replace the refusal). The failure path only.
function _core_error(what::AbstractString, rc::Int64)
    r = Ref{Int64}(0)
    GC.enable_finalizers(false)
    asked = try
        ccall(_fp_core_last_error_result[], Int64, (Ptr{Int64},), r)
    finally
        GC.enable_finalizers(true)
    end
    (asked != 0 || r[] == 0) && return MojolearnError(:Error, "mojolearn core: $what failed (code $rc) with no error text")
    try
        v = _result_tree(_result_read(r[]))  # (lane fields-form: the refusal's one read)
        fields = Dict{String,String}(String(k) => String(x) for (k, x) in pairs(v)
                                     if !(k in (:kind, :message, :text, :problems)))
        problems = Tuple{String,Union{Nothing,String},String}[
            (String(p[1]), p[2] === nothing ? nothing : String(p[2]), String(p[3])) for p in get(v, :problems, ())]
        return MojolearnError(Symbol(v.kind), String(v.message), fields, problems)
    finally
        ccall(_fp_result_free[], Int64, (Int64,), r[])
    end
end

@inline function _check(what::AbstractString, rc::Int64)
    rc == 0 && return nothing
    rc == 4 && throw(_StaleForm())  # MOJOLEARN_FORM_STALE
    throw(_core_error(what, rc))
end

# THE TEXT BUFFER PROTOCOL ("length, then bytes"), read in ONE place (lane thin9-g2, py-thin's `_text_answer`: it
# replaces the hand copies in the notices, the state class, the version, model_format, the RESULT's field names and
# the model / state saves). `call(buf, cap, len)` makes the entry's call: first with (C_NULL, 0) to ask the length into
# `len[]`, then once with `len[]` bytes (+ 1 for a text's NUL); each refusal raised in `what`'s words. `_sized_bytes`
# answers the bytes (a model file, a state blob), `_text_answer` the text.
function _sized_bytes(call, what::AbstractString, nul::Bool)
    len = Ref{Int64}(0)
    _check(what, call(C_NULL, 0, len))
    buf = Vector{UInt8}(undef, max(len[] + Int64(nul), 1))
    _check(what, call(buf, length(buf), len))
    return resize!(buf, len[])
end
_text_answer(call, what::AbstractString) = String(_sized_bytes(call, what, true))

# ---- Python's None, and "not given"
#
# THE RULE (one sentence, the user's): `nothing` is Python's None, and a keyword you do not pass keeps the core's
# default. So `KMeans(random_state = nothing)` sends None (the core refuses it in its words where the parameter takes
# no None), and `KMeans()` sends nothing for random_state. `_UNSET` is the generated keywords' internal default only:
# never a user's value, never sent.
struct _Unset end
const _UNSET = _Unset()
Base.show(io::IO, ::_Unset) = print(io, "(not given)")

# lane w1232a (the schema's "mask_of", Stats.Mstats): an array with `missing` values given where the function takes a mask
# beside it: its values (a number under each missing one, which the mask leaves out) and the mask that says which. Of a list
# of samples, one each. Any other array, and a mask given by name, go as they are.
_has_missing(x) = x isa AbstractArray && Missing <: eltype(x) && nonmissingtype(eltype(x)) <: Number
_unmasked(x) = _has_missing(x) ? coalesce.(x, false) : x
_mask_of(x) = UInt8.(ismissing.(x))
_mask_twice(name) = throw(ArgumentError("$name is given twice: the array has missing values, which are its mask"))
function _mask_given(x, mask, name::String)
    (_has_missing(x) && any(ismissing, x)) || return mask
    (mask isa _Unset || mask === nothing) || _mask_twice(name)
    return _mask_of(x)
end
_unmasked_each(xs) = xs isa Union{Tuple,AbstractVector} && any(_has_missing, xs) ? map(_unmasked, xs) : xs
function _masks_given(xs, masks, name::String)
    (xs isa Union{Tuple,AbstractVector} && any(x -> _has_missing(x) && any(ismissing, x), xs)) || return masks
    (masks isa _Unset || masks === nothing) || _mask_twice(name)
    return map(x -> _has_missing(x) ? _mask_of(x) : zeros(UInt8, size(x)), xs)
end

# ---- the model

"""
    AbstractEstimator

The supertype of every Mojolearn model.
"""
abstract type AbstractEstimator end

"""
    Estimator{N} <: AbstractEstimator

A Mojolearn model of the estimator `N` (`KMeans === Estimator{:KMeans}`). It holds the core's state handle, made
when the model is constructed (the constructor's checks run then) and freed once: by `close(model)` or by the
garbage collector. A closed model refuses every call. Fitted attributes read as properties: `model.coef_`.
"""
mutable struct Estimator{N} <: AbstractEstimator
    handle::Int64                               # the core's state handle; 0 once freed
    family::Int64
    mask::Int64                                 # MOJOLEARN_CAN_* of the state's kind, read once at construction
    session::UInt64
    params::Vector{Pair{Symbol,Any}}            # the values given at construction (and set_params!)
    fitted::Bool
    state_lock::ReentrantLock                   # one task on the state at a time ("THREADS")
    # (lane thin8-g2: `grid`, a ParameterGrid's entries copied from the caller's value, is deleted: the core answers the
    # grid it holds, each candidate as its values (core-forms B3, `_candidates`); a loaded or cloned grid reads the same)
    # ABI 11 (decision (q), MOJOLEARN_VALUE_LENT): the buffers an ARRAY / INTEGERS value of the construction or of
    # set_params! was LENT from (the caller's Vector itself, or the one row-major copy of a Matrix), by parameter name:
    # held beside the handle while the state may read them (replaced by set_params!; dropped with the model)
    lent::Dict{String,Any}
    # lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the construction keeps (an optimizer's params: the caller's
    # own Float32 arrays, written in place by the core), passed as every "held" array of a later call (`_call_rich`)
    held::Vector{Any}
    # lane predict-cache: the presented forms of its plain calls (key, the counts it was asked at (`_form_gen`), the
    # core's 17 words; `_kept_form`), at most `_FORM_SLOTS`, the oldest replaced first (`kept_next`); used under
    # `state_lock`. A new model (made, loaded, restored, cloned) keeps none; close empties it.
    kept_forms::Vector{Tuple{Vector{Int64},Tuple{UInt64,UInt64},Vector{Int64}}}
    kept_next::Int
    form_own::UInt64                            # audit predict-cache: its own change count (`_own_changed!`)
end

# The counts a kept form was asked at: the model's own change count and the process-wide one (defined after the
# struct, whose field it reads).
_form_gen(@nospecialize(m::Estimator)) =(m.form_own, _FORM_GENERATION[])

# A model around a state handle the core just made (construction, clone, load, a handle-valued attribute): freed once
# from here on, whatever follows; its kind's capability mask read once.
function _model(::Type{Estimator{N}}, handle::Int64, family::Int64, params::Vector{Pair{Symbol,Any}}) where {N}
    m = Estimator{N}(handle, family, Int64(0), _SESSION[], params, false, ReentrantLock(), Dict{String,Any}(), Any[],
                     Tuple{Vector{Int64},Tuple{UInt64,UInt64},Vector{Int64}}[], 0, UInt64(0))
    finalizer(_finalize, m)
    # lane wiring-core (no adapter shifts an index): Julia counts from 1; the library adds the base to this state's
    # position outputs (attributes, method outputs, get_params). Every model is made here, once
    _fp_estimator_index_base[] == C_NULL ||
        ccall(_fp_estimator_index_base[], Int64, (Int64, Int64), handle, Int64(1))
    _read_mask!(m)
    return m
end

# Every model is one value in a broadcast (`predict.(Ref(m), Xs)` is not needed: `predict.(m, Xs)` works), also a model
# that iterates (a ParameterGrid).
Base.broadcastable(m::AbstractEstimator) = Ref(m)

const _FIELDS = fieldnames(Estimator{:x})

@inline function Base.getproperty(@nospecialize(m::Estimator), s::Symbol)
    s in _FIELDS && return getfield(m, s)
    return attribute(m, s)
end

# `model.name = value` of a name that is no model field assigns the fitted attribute (`set_attribute!`), as Python's
# `est.components_ = ...`; a field is set as Julia sets it.
function Base.setproperty!(@nospecialize(m::Estimator), s::Symbol, v)
    # (every Estimator{N} has the same fields: their types read from one, so the call compiles once for every N)
    s in _FIELDS && return setfield!(m, s, convert(fieldtype(Estimator{:x}, s), v))
    set_attribute!(m, s, v)
    return v
end

"""
    set_attribute!(model, name, value)

Assigns the fitted attribute `name` of a fitted model (its Python name: `IncrementalPCA`'s `components_`, `KernelPCA`'s
`eigenvectors_`, ...); the next call uses it. `value` is an array of the attribute's current shape. The core takes
only an attribute it declares assignable and refuses any other, a shape or a dtype in Python's words. `model.name =
value` is the same.
"""
set_attribute!(@nospecialize(m::Estimator), name::Symbol, value) =set_attribute!(m, String(name), value)
function set_attribute!(m::Estimator{N}, name::AbstractString, value) where {N}
    # lane thin9-g2 (api-fix "FOR THE LANGUAGE LANES": every assignable attribute, the 19 new ones included): ONE call
    # of mojolearn_estimator_set_attribute with the value described as every array argument is (THE COPY RULE); the
    # core decides which attribute is assignable and checks the shape and dtype, converts once and copies
    h = _live(m)
    a = _array_arg(value, String(name))
    d = a.data
    # (described: the core reads the shape from the descriptor, a rank-1 value as its 1 x n row; lane last-g2: the
    # dense Vector's 1 x n words here deleted with the dense path)
    _serially(m) do
        GC.@preserve d begin
            rc = ccall(_fp_estimator_set_attribute[], Int64, (Cstring, Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Int64),
                       String(N), h, name, _ptr(a), a.rows, a.cols, a.dtype)
            _own_changed!(m)  # (lane predict-cache: its kept presented forms go stale, `_kept_form`)
            _check("estimator_set_attribute", rc)
        end
    end
    return m
end
Base.propertynames(m::Estimator{N}, private::Bool = false) where {N} =
    private ? (_FIELDS..., _attribute_names(Estimator{N})...) : _attribute_names(Estimator{N})

Base.deepcopy_internal(m::Estimator, ::IdDict) =
    throw(ArgumentError("a Mojolearn model's native state is not copied: make the model again, or use " *
                        "save_state / restore_state"))

function Base.show(io::IO, m::Estimator{N}) where {N}
    print(io, N, "(")
    join(io, ("$k = $(repr(v))" for (k, v) in m.params), ", ")
    print(io, ")")
    m.handle == 0 ? print(io, " [closed]") : m.fitted && print(io, " [fitted]")
end

# What the generated file gives per estimator; an estimator without value forms or readings has these.
const _NO_TYPES = Dict{String,String}()
# lane adapt2 (offer.attribute_answer): name => (:class_value, text) | (:param,) (the core answers it; its dicts are
# Dicts) | (:json_of, slot). (lane adopt-jl-lean, core-forms B1: (:dict_keys, keys) and (:keyed, keys attribute) are
# the core's present answers, no longer emitted)
# (ABI 14, lane adapters2: a sentinel attribute is the core's PRESENT_OPTIONAL / PRESENT_NONE form, never decoded here;
# ABI 15, lane adapters-thin: every other container attribute is the core's PRESENT_RESULT, read nested)
_answers(::Type) = Dict{String,Tuple}()
_readings(::Type) = _NO_TYPES
_param_names(::Type) = ()
# ABI 14 (lane adapters2; core-params rows 11, 18): the params whose nested value (a param_grid, a JSON-text param's
# Dict / Vector) goes as ONE TREE value (`_pack_tree!`): the core checks the grid and writes the JSON
_tree_params(::Type) = ()
_attribute_names(::Type) = ()
_methods(::Type) = ()
# lane W2-GEN: the names of an estimator's parameters that are positions (the library applies the base: `_model`;
# read here by set_params!'s lending and by the test runners); its "compose" attributes. (thin6-g2: `_positions`, the attributes `_from0` mapped, and `_model_file`, the
# adapter's model-file refusal, are deleted: the core refuses a save or load of a class without model files.)
_position_params(::Type) = ()
# (lane adopt-jl-lean, core-forms B1: `_composes`, the "compose" attributes' field tables, is deleted: the core answers
# a composed object, mojolearn_estimator_present)
# lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): the attributes that are the model itself ("self"), that
# hold a text ("text": name => form) or a list of byte strings ("ragged_lengths")
_selves(::Type) = ()
# (lane adopt-jl-lean, core-forms B1: `_texts`, the text attributes' forms, is deleted: the core decodes the text)
# (lane adopt-jl-lean, core-forms B1: `_raggeds`, the lists of byte strings, is deleted: the core answers their LIST)

# lane wire-gen (C52): the value kinds of ABI 13 (capi/mojolearn_core.h MOJOLEARN_VALUE_TENSORS / _BYTES)
const _VALUE_TENSORS = Int64(10)
const _VALUE_BYTES = Int64(15)

"""
    MojolearnTensor

A tensor of an ops `Session` (or of a block's session): the session model and the core's id of the tensor. Every
operation of the session takes and returns these; the values live in the core until `numpy(session, t)` reads them.
"""
struct MojolearnTensor
    session::Any
    id::Int64
end
Base.show(io::IO, t::MojolearnTensor) = print(io, "MojolearnTensor(", t.id, ")")

# ---- lanes w885, w897: the library in an ops Session, as its references write it: s.fft.rfft(x; n = 8), s.PCA().fit(x)

# a value sent as ONE TREE whatever it holds (a session's arguments: a list of tensors is a list of arguments), and one of
# its arrays, an entry of the call's array block (its place there, from 0)
struct _AsTree
    value::Any
end
struct _BlockItem
    place::Int64
end

"""
    SessionFunctions

The library's functions on a session's tensors, by their references' names: `s.signal` is SciPy's signal module and
`s.signal.find_peaks(x; height = 0.5)` the function, called with its arguments in the reference's order and by its names,
a tensor of the session wherever the reference takes an array. One output is a tensor; several are a `NamedTuple` of them.
"""
struct SessionFunctions
    session::Any
    path::String
    model::Any
end
SessionFunctions(session, path::String) = SessionFunctions(session, path, nothing)
Base.show(io::IO, f::SessionFunctions) = print(io, getfield(f, :path), " of a Session")
Base.getproperty(f::SessionFunctions, s::Symbol) =
    SessionFunctions(getfield(f, :session), string(getfield(f, :path), ".", s))

(f::SessionFunctions)(args...; kwargs...) =
    _in_session(getfield(f, :session), getfield(f, :path), args, kwargs, getfield(f, :model))

"""
    SessionEstimator

An estimator of a session: `pca = s.PCA(n_components = 3).fit(x)`, `z = pca.transform(x)`, `pca.components_`. Its methods take
and answer tensors of the session, each call a node of it, and its fitted state is a value of the session: a saved program
carries it. The class, its methods, its arguments and its fitted attributes are those of the estimator of that name; what it
cannot do it refuses in the same words.
"""
mutable struct SessionEstimator
    session::Any
    class::String
    state::Any
end
Base.show(io::IO, e::SessionEstimator) = print(io, getfield(e, :class), " of a Session")
Base.propertynames(e::SessionEstimator, private::Bool = false) = _attribute_names(Estimator{Symbol(getfield(e, :class))})
function Base.getproperty(e::SessionEstimator, s::Symbol)
    session, class = getfield(e, :session), getfield(e, :class)
    path = string(class, ".", s)
    # (feature_names_in_: every class's, the names of the columns it was fitted on; no class's own list has it)
    s in _attribute_names(Estimator{Symbol(class)}) || s === :feature_names_in_ || return SessionFunctions(session, path, e)
    return _in_session(session, path, (), (), e)
end

# THE ONE CALL a session makes of a function, a class or a class's member at `path`: the arguments as they were written, by
# position and by name; the core binds them. `model`: the session's estimator it was called on
function _in_session(session, path::String, args, kwargs, model)
    block = Any[]
    if model !== nothing
        args = map(_session_table, args)
        # (by name only X and y: any other NamedTuple of vectors is the mapping it is)
        kwargs = Dict{Symbol,Any}(k => (k === :X || k === :y ? _session_table(a) : a) for (k, a) in pairs(kwargs))
    end
    positional = Any[_session_given(a, block) for a in args]
    model === nothing || pushfirst!(positional, getfield(model, :state))
    given = Dict{Symbol,Any}(Symbol("function") => path)
    isempty(positional) || (given[:positional] = _AsTree(positional))
    isempty(kwargs) || (given[:arguments] = _AsTree(Dict{String,Any}(String(k) => _session_given(a, block) for (k, a) in kwargs)))
    isempty(block) || (given[:arrays] = block)
    return _function_answer(session, model, _call_rich(session, _M_Session_function, (), given))
end

# A table given to an estimator of a session, a NamedTuple of its columns (Tables.columntable(df)), with their names: one of
# numbers as the matrix it is, any other column by column, one that holds no numbers as the list of its cells (missing:
# none). Layout only: the core keeps the names and reads the columns. Any other value as it is.
function _session_table(a)
    (a isa NamedTuple && !isempty(a) && all(c -> c isa AbstractVector, values(a))) || return a
    names = Any[String(n) for n in keys(a)]
    all(c -> eltype(c) <: Number, values(a)) &&
        return NamedTuple{(Symbol("@table"), Symbol("@array"))}((names, hcat(values(a)...)))
    cells(c) = Any[x === missing ? nothing : x isa AbstractString ? String(x) : x for x in c]
    columns = map(c -> eltype(c) <: Number ? c : cells(c), a)
    return NamedTuple{(Symbol("@table"),)}((columns,))
end

# an argument of a session's call: an array of the caller's (any `_function_array` takes) an entry of the call's block, an
# object that stands for the array it holds (BFGS()) that array under the core's mark (autograd/function_bind.mojo "@held"),
# an estimator of the session the tensor it is, any other as it is. (One function: DLPackOwner and FittedObject are defined
# further down this file, so no method here may name them in its signature.)
function _session_given(a, block)
    if a isa SessionEstimator
        return getfield(a, :state)
    elseif a isa AbstractArray{<:Number} || a isa DLPackOwner
        push!(block, a)
        return _BlockItem(length(block) - 1)
    elseif a isa AbstractVector
        return Any[_session_given(x, block) for x in a]
    elseif a isa Tuple || a isa NamedTuple
        return map(x -> _session_given(x, block), a)
    elseif a isa AbstractDict
        return Dict{Any,Any}(k => _session_given(x, block) for (k, x) in a)
    elseif a isa Pair  # (a named step, "scale" => s.StandardScaler())
        return first(a) => _session_given(last(a), block)
    elseif a isa FittedObject
        name = get(_OBJECT_GIVEN, getfield(a, :kind), nothing)
        name === nothing && throw(ArgumentError("a $(getfield(a, :kind)) is not an argument of a session's function"))
        given = Dict{String,Any}("@held" => _session_given(getfield(a, :held)[name], block))
        for (argument, held, value) in get(_OBJECT_BESIDE, getfield(a, :kind), Tuple{String,String,Any}[])
            given[argument] = held == "" ? value : _session_given(getfield(a, :held)[held], block)
        end
        return given
    elseif a isa _ReadyObject
        return _session_given(_ready(a), block)
    end
    return a
end

# A session's properties: its fields, else the modules, functions and estimators of the library by name (it has no fitted
# attribute)
@inline function Base.getproperty(m::Estimator{:Session}, s::Symbol)
    s in _FIELDS && return getfield(m, s)
    s in _attribute_names(Estimator{:Session}) && return attribute(m, s)
    return SessionFunctions(m, String(s))
end

"""
    sparse_tensor(data, indices, indptr, shape; format = "csr")

A sparse matrix whose parts are tensors of a `Session`, by the names of SciPy's parts: what a sparse function is given in a
session (`s.sparse.linalg.spsolve(A, b)`), and what one answers. `format` "csc" is a CSC matrix; for "coo", `indices` are
the columns and `indptr` the rows. `shape` is `(rows, columns)`, or a tensor holding them. Rows and columns count from 0.
"""
function sparse_tensor(data, indices, indptr, shape; format::AbstractString = "csr")
    minor, major = format == "coo" ? (:col, :row) : (:indices, :indptr)
    return NamedTuple{(Symbol("@sparse"), :data, minor, major, :shape)}((String(format), data, indices, indptr, shape))
end

# An answer in a session as Julia holds it: one output itself, several a NamedTuple; the parts of one output
# ("lap.indptr", "coeffs.0") put together; an output the core names a class of an estimator of it; output `state` the one
# `model` is from here on, and `model` itself the answer when there is no other (fit). Layout only.
function _function_answer(session, model, got)
    tensors = Any[isempty(c) ? t : SessionEstimator(session, String(c), t) for (t, c) in zip(got.outputs, got.classes)]
    names = String[String(n) for n in got.names]
    if got.state > 0
        setfield!(model, :state, getfield(tensors[got.state], :state))
        deleteat!(tensors, got.state)
        deleteat!(names, got.state)
        isempty(tensors) && return model
    end
    for (k, name) in enumerate(names)  # driver-loop: over one answer's tensors (a handful)
        endswith(name, ".@texts") || continue  # (it stands for texts, which the session's function_value of it answers)
        tensors[k] = _call_rich(session, _M_Session_function_value, (), Dict{Symbol,Any}(:h => tensors[k]))
        names[k] = String(chop(name; tail = 7))
    end
    order, parts = String[], Dict{String,Any}()
    for (name, tensor) in zip(names, tensors)  # driver-loop: over one answer's tensors (a handful)
        at = findfirst('.', name)
        whole = at === nothing ? String(name) : String(name[1:at-1])
        whole in order || push!(order, whole)
        if at === nothing
            parts[whole] = tensor
        else
            push!(get!(() -> Pair{String,Any}[], parts, whole), String(name[at+1:end]) => tensor)
        end
    end
    values = Any[_answer_part(parts[n]) for n in order]
    length(values) == 1 && return values[1]
    return NamedTuple{Tuple(Symbol.(order))}(Tuple(values))
end
_answer_part(tensor) = tensor
function _answer_part(fields::Vector{Pair{String,Any}})
    by = Dict(fields)
    issetequal(keys(by), ("data", "indices", "indptr", "shape")) &&
        return sparse_tensor(by["data"], by["indices"], by["indptr"], by["shape"])
    all(p -> all(isdigit, first(p)), fields) && return Any[last(p) for p in fields]
    return NamedTuple{Tuple(Symbol.(first.(fields)))}(Tuple(last.(fields)))
end

_estimator_name(::Estimator{N}) where {N} = String(N)

@inline function _locked(f, lk::ReentrantLock)
    lock(lk)
    try
        return f()
    finally
        unlock(lk)
    end
end

# A call that names the model's state: under the model's own lock (one state from one thread at a time; "THREADS").
# The process-wide lock is the core's (core/process_lock.mojo).
@inline _serially(f, @nospecialize(m::Estimator)) = _locked(f, getfield(m, :state_lock))

# THE ONE COMPILED CALL PATH (wave 10, Andrew 2026-12-12: box job cpc1-0089's Julia tests): every function of this file
# that takes a model and does not read its class from the type parameter declares it `@nospecialize(m::Estimator)`,
# so the path a fit, a call or an attribute read takes is compiled once for every estimator, not once per
# Estimator{N} (about 540 classes: each shard compiled the whole path again for each class its cases touched). The
# fields of every Estimator{N} are the same, so their reads stay inferred; the generated wrappers are one-line
# forwards into this path, and src/Mojolearn.jl precompiles it.

# The live handle of a model, or a refusal in words.
function _live(@nospecialize(m::Estimator))
    h = m.handle
    if h == 0
        # lane del-g2 (core12): the core's words for a closed model of this class (its schema's, else "RuntimeError:
        # this <Class> has been closed"), read on this refusal path only; deleted: the adapter's own ValueError words.
        # Lane adopt-jl-lean (core-forms B8b): asked AS A REFUSAL (buf NULL, cap -1), so the core classes it and
        # `_core_error` reads its kind and message (was: the text read back and classed here)
        rc = ccall(_fp_estimator_closed_text[], Int64, (Cstring, Ptr{UInt8}, Int64, Ptr{Int64}), _estimator_name(m),
                   C_NULL, Int64(-1), C_NULL)
        throw(_core_error("estimator_closed_text", rc))
    elseif m.session != _SESSION[]
        throw(MojolearnError(:ValueError, "ValueError: this $(_estimator_name(m)) was made in another process: its " *
                                          "native state lives in the process that made it; use save_state / " *
                                          "restore_state, or make it again"))
    end
    return h
end

# FREE once, with no lock: the header lets a free run on any thread at once (the core's state table locks itself), so
# a finalizer frees at once, wherever it runs. `explicit`: close(); a finalizer at process exit frees nothing.
function _free!(@nospecialize(m::Estimator), explicit::Bool)
    h = m.handle
    (h == 0 || m.session != _SESSION[] || (!explicit && _EXITING[])) && return nothing
    m.handle = 0
    ccall(_fp_member_free[], Int64, (Int64, Int64), m.family, h)
    return nothing
end
_finalize(@nospecialize(m::Estimator)) = _free!(m, false)

"""
    close(model)

Free the model's native state now (the garbage collector frees it otherwise). Safe to call twice; a closed model
refuses every later call. A call of the model in flight on another task finishes first.
"""
Base.close(@nospecialize(m::Estimator)) = _serially(() -> (_forget_forms!(m); _free!(m, true)), m)

# Lane w646 (method parity): a class whose Python close() is its own method (a decode session's, a safetensors file's,
# a distributed program's: the core's close) extends Base.close for THAT type only (generated: `Base.close(model::
# Session) = _close_with!(() -> <the core's close>, model)`): the core's close runs once on a live model, then the
# model is freed by every model's close above (Base.invoke: the method of Estimator), so close(model) still frees it
# and a second close is safe. Was LEFT ("Base.close is the runtime's for every model"). Cost: one handle compare and
# the one call, only in close.
function _close_with!(core_close, @nospecialize(m::Estimator))
    try
        m.handle == 0 || core_close()
    finally
        Base.invoke(Base.close, Tuple{Estimator}, m)
    end
    return nothing
end

# ---- values: Julia values -> the core's named values (capi/mojolearn_core.h "named parameter values")

# The named values of one call: built once, their C arrays made by `_with_named` for the call only.
struct _Named
    keys::Vector{String}
    kinds::Vector{Int64}
    numbers::Vector{Float64}
    integers::Vector{Int64}
    # a String (a NUL-terminated C string), or (TEXTS) a Vector{UInt8} of NUL-ended values back to back, or nothing
    texts::Vector{Any}
    # a Vector{Float64} (NUMBERS, ARRAY, DICT), or (INTEGERS, DATETIMES) a Vector{Int64} of exact elements, or nothing
    tuples::Vector{Any}
    handles::Vector{Union{Nothing,Vector{Int64}}}
    nested::Vector{AbstractEstimator}           # the models whose handles travel: kept alive through the call
    keep::Vector{Any}                           # the arrays a strided descriptor or a TREE value points into
end
_Named() = _Named(String[], Int64[], Float64[], Int64[], Any[], Any[], Union{Nothing,Vector{Int64}}[],
                  AbstractEstimator[], Any[])

function _push!(v::_Named, key::String, kind::Integer; number::Float64 = 0.0, integer::Int64 = Int64(0),
                text::Union{Nothing,String,Vector{UInt8}} = nothing,
                tuple::Union{Nothing,Vector{Float64},Vector{Int64}} = nothing,
                handles::Union{Nothing,Vector{Int64}} = nothing)
    occursin('\0', key) && throw(ArgumentError("a parameter name holds a NUL character"))
    # every text travels as a NUL-terminated C string (a TEXT value): a
    # NUL inside would cut it short without a word. A text value or a list of texts holding NUL never reaches here:
    # `_pack!` sends it as a TREE whose TEXT leaves carry their lengths; what remains (a callable's repr has its NULs
    # replaced, a big integer's digits) is refused
    text isa String && occursin('\0', text) && throw(ArgumentError("$key holds a NUL character"))
    push!(v.keys, key)
    push!(v.kinds, Int64(kind))
    push!(v.numbers, number)
    push!(v.integers, integer)
    push!(v.texts, text)
    push!(v.tuples, tuple)
    push!(v.handles, handles)
    return v
end

const _TextLike = Union{AbstractString,Symbol}

_is_word(e) = e isa _TextLike && String(e) in ("drop", "passthrough")
_list_word(e) = String(e) == "drop" ? Int64(_LIST_WORDS.drop) : Int64(_LIST_WORDS.passthrough)

# A list of models (a meta-estimator's `estimators`): plain, or of name => model pairs; "drop" / "passthrough" where
# the parameter takes them. It counts as models only when at least one element IS a model. ABI 15 (lane adapters-thin,
# K7 row 36): the names are sent AS GIVEN ("" for an unnamed item); the core decides all-or-none in its words.
function _estimator_list(x)
    # a container of numbers is never one (no scan of a numeric array parameter)
    (x isa AbstractVector || x isa Tuple) && !isempty(x) && !(eltype(x) <: Real) || return nothing
    named(e) = e isa Pair && first(e) isa _TextLike
    items = Any[named(e) ? last(e) : e for e in x]
    # (name => item pairs count whenever every item is a model or a word, all "drop" included: the core answers
    # scikit-learn's all-dropped words; a plain list counts only with one model in it)
    all(named, x) || any(e -> e isa AbstractEstimator, items) || return nothing
    all(e -> e isa AbstractEstimator || _is_word(e), items) || return nothing
    return items, any(named, x) ? String[named(e) ? String(first(e)) : "" for e in x] : nothing
end

"""The core's named value of one Julia value (a construction, a fit's or a method's keyword, a function's value).
A Bool vector and a
single text go UNTYPED and the core reads them by the parameter's stated type, a construction's, a method keyword's
and a function's value alike (capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED); an integer vector is INTEGERS and a real
vector an ARRAY by their element type, as Python sends them (the core makes either the parameter's array or list)."""
function _pack!(v::_Named, key::String, x)
    if x === nothing
        _push!(v, key, _VALUE.None)
    elseif x isa AbstractVector{Bool}
        # lane wiring-rows (plan "bools_mask": TotalCountNormalizer's columns). Lane core-asks (item 4; was this
        # adapter's read of "bools_mask" in the parameter's type, then INTEGERS | BOOLS, else an ARRAY of 0 / 1): a Bool
        # vector DESCRIBED as Julia holds it (MOJOLEARN_DTYPE_BOOL) and UNTYPED: the core reads a mask where the
        # parameter takes "bools_mask" / "integers", its exact 0 / 1 where it takes an array, list or tuple (the B5 rule)
        _push_described!(v, key, _VALUE.list | _VALUE_UNTYPED, x)
    elseif x isa Bool
        _push!(v, key, _VALUE.bool; number = x ? 1.0 : 0.0, integer = Int64(x))
    elseif x isa Integer && !(typemin(Int64) <= x <= typemax(Int64))
        # the header's one form of an integer outside int64: UNTYPED | INT, its decimal spelling (the core takes the
        # low word itself, or reads the digits, or refuses it in the parameter's words). Was a TEXT value
        _push!(v, key, _VALUE.int | _VALUE_UNTYPED; text = string(x))
    elseif x isa Integer
        i = Int64(x)    # (inside Int64, tested above)
        _push!(v, key, _VALUE.int; number = Float64(i), integer = i)    # exact: the core reads `integers`
    elseif x isa Real
        _push!(v, key, _VALUE.float; number = Float64(x))
    elseif x isa _TextLike && occursin('\0', String(x))
        # a text value ends at its NUL: a text holding one travels as a TREE of one TEXT leaf with its length
        # (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as Python sends it; the core takes it where it can (a
        # tokenizer's text) and refuses it in its own words elsewhere
        _pack_tree!(v, key, String(x))
    elseif x isa _TextLike
        # lane core-asks (item 4; was `_names_keywords`, get_feature_names_out's input_features given one text): ONE
        # text, UNTYPED: the core makes it a list of one where the parameter's type takes texts and not a str, the TEXT
        # elsewhere (the B5 rule R and MATLAB send), for every parameter and every function value
        _push!(v, key, _VALUE.str | _VALUE_UNTYPED; text = String(x))
    elseif x isa MojolearnTensor
        # lane wire-gen (C52): a session tensor is its id, an INT
        _push!(v, key, _VALUE.int; number = Float64(x.id), integer = x.id)
    elseif (x isa AbstractVector || x isa Tuple) && !isempty(x) && all(e -> e isa MojolearnTensor, x)
        # (ABI 13, A3.3) a list of session tensors: TENSORS, the count and the ids
        _push!(v, key, _VALUE_TENSORS; integer = Int64(length(x)), handles = Int64[e.id for e in x])
    elseif (x isa AbstractVector || x isa Tuple) && !isempty(x) && all(e -> e isa AbstractVector{UInt8}, x)
        # (ABI 13, A3.3) a list of byte strings that may hold NUL (lm1): BYTES, the bytes back to back and the lengths
        _push!(v, key, _VALUE_BYTES; integer = Int64(length(x)), text = Vector{UInt8}(reduce(vcat, x; init = UInt8[])),
               handles = Int64[length(e) for e in x])
    elseif x isa AbstractEstimator
        push!(v.nested, x)
        _push!(v, key, _VALUE.estimator; integer = _live(x))   # the core clones its settings at once
    elseif (list = _estimator_list(x)) !== nothing
        items, names = list
        handles = Int64[e isa AbstractEstimator ? _live(e) : _list_word(e) for e in items]
        for e in items
            e isa AbstractEstimator && push!(v.nested, e)
        end
        # lane w712: the names as DESCRIBED TEXTS (a label array's one form): any character but NUL may be in a name,
        # and the core refuses a NUL (was: joined by a separator, one inside a name splitting it)
        d = names === nothing ? nothing : _text_labels_arg(names).data
        d === nothing || push!(v.keep, d)
        _push!(v, key, _VALUE.estimator_list | (d === nothing ? Int64(0) : _VALUE_STRIDED);
               integer = Int64(length(items)), tuple = d === nothing ? nothing : d.words, handles = handles)
    elseif x isa Tuple && all(e -> e isa Real, x)
        # a Python tuple of numbers (MinMaxScaler's feature_range)
        t = Float64[Float64(e) for e in x]
        _push!(v, key, _VALUE.tuple; integer = Int64(length(t)), tuple = t)
    elseif x isa AbstractArray{<:Dates.DateTime} && ndims(x) <= 2
        # ABI 11 (decision (s)) / ABI 14 (core-admission row 3): DATETIMES (ProphetForecaster's changepoints), DESCRIBED
        # (MOJOLEARN_VALUE_STRIDED): a matrix in Julia's own order, never reordered here; the core converts once and
        # refuses it in the parameter's words elsewhere
        _push_described!(v, key, _VALUE_DATETIMES, x)
    elseif x isa Function
        # ABI 11 (decision (s)): CALLABLE, passed through with its repr; the core never calls it and refuses it in the
        # parameter's own words, naming the native alternative (no refusal decided here)
        _push!(v, key, _VALUE_CALLABLE; text = replace(repr(x), '\0' => ' '))
    elseif x isa AbstractArray{<:Real} && ndims(x) >= 2 && ndims(x) <= 8
        # an ARRAY (ABI 14, core-admission W-ADM3): DESCRIBED as Julia holds it (MOJOLEARN_VALUE_STRIDED: column-major,
        # any real eltype); the core copies it once into its row-major float64 form. (Deleted: the row-major copy.)
        # Lane w560-array-params: of ANY rank 2 .. 8 (was a matrix only; a 3-D array fell to a TREE the core refused):
        # the descriptor states its shape and element type, which reach the parameter (a row that reads them takes
        # them, any other refuses a rank above 2 in its words)
        _push_described!(v, key, _VALUE.array, x)
    elseif x isa AbstractVector{<:Integer}
        # ABI 10 (decision (c)): a list of whole numbers travels EXACT, as INTEGERS (naive Bayes classes above 2^53, a
        # GBDT's index lists, partial_fit's classes); the core keeps their float64 view beside them and makes them the
        # parameter's ARRAY or list (core/member_schema.mojo `_kind_phase`; lane core-asks item 4: was an ARRAY here
        # where this adapter read "array" and not "integers" in the parameter's type). A Vector{Int64} is passed as it
        # is (lent, never copied); any other integer eltype is DESCRIBED (ABI 14: the core converts once)
        if x isa Vector{Int64}
            _push!(v, key, _VALUE.integers; number = 0.0, integer = Int64(length(x)), tuple = x)
        else
            _push_described!(v, key, _VALUE.integers, x)
        end
    elseif x isa AbstractVector{<:Real}
        # a Vector of reals is an ARRAY (a Vector{Float64} as it is, lent where a construction lends; another eltype or
        # view DESCRIBED, ABI 14); the core takes it as a list where the parameter takes a list and no array
        # (core/member_schema.mojo `_kind_phase`, as for Python's arrays). Lane core-asks (item 4; was this adapter's
        # read of "array" in the parameter's type, a list of numbers otherwise)
        if x isa Vector{Float64}
            _push!(v, key, _VALUE.array; number = 0.0, integer = Int64(length(x)), tuple = x)
        else
            _push_described!(v, key, _VALUE.array, x)
        end
    elseif (x isa AbstractVector || x isa Tuple) && !isempty(x) && (eltype(x) <: _TextLike || all(e -> e isa _TextLike, x))
        # (lane w663a: a Vector{String} is a list of texts by its element type, decided at compile time; only a
        # Vector{Any} or a mixed Tuple tests its items)
        # ABI 16 (lane w663, task L2): a list of texts (Harmony's reference values, a categories list, partial_fit's
        # text classes, an index's names) as ONE TEXT COLUMN: the values' bytes back to back and their n + 1 Int64
        # offsets (`_text_column`, one pass); a NUL inside a text is an ordinary byte (was: such a list sent as a TREE)
        bytes, offsets = _text_column(x)
        _push!(v, key, _VALUE.text_column; number = 8.0, integer = Int64(length(x)), text = bytes, tuple = offsets)
    elseif x isa AbstractDict || x isa NamedTuple || x isa AbstractVector || x isa Tuple
        # ABI 14 (core-params W9): any nested value (a Dict, a Vector of Dicts, nested lists) is ONE TREE value; a Dict
        # given to a dict parameter (class_weight) is that TREE too: the core reads its one dict node as the DICT value
        # and refuses mixed keys or non-number values in its words (lane core12; lane del-g2 deleted `_pack_dict!`); the
        # core reads every TREE (its JSON text, a grid's candidates, param groups). ABI 15 (lane adapters-thin, K7 rows 7, 8): explicit folds ([(train, test), ...]) are such a value too, laid out as any other
        # (each side a LIST of INT nodes), sent as given (Julia's rows count from 1); the core recognises the folds and
        # shifts their rows once by the CALL's base (lane core12: the state's base, or the construction's / function's
        # "__index_base__" 1). (Deleted: `_is_side`, `_is_fold`, `_is_fold_pairs`, `_fold_pairs!`: the folds detection
        # and THE FOLDS WORDS; lane del-g2: the MOJOLEARN_VALUE_BASE1 mark on the TREE.)
        _pack_tree!(v, key, x)
    elseif x isa _AsTree
        _pack_tree!(v, key, x.value)
    else
        # any other value goes over as a TREE of one TREE_OTHER leaf (its type's name): the core refuses it in its
        # words (src/capi/mojolearn_core_capi.mojo `_c_named_into`, the TREE_OTHER check). (Deleted: Julia's own
        # ArgumentError for a value of a type the core does not take.)
        _pack_tree!(v, key, x)
    end
    return v
end

# ABI 14 (lane adapters2; core-admission W-ADM3): an INTEGERS / DATETIMES / ARRAY value DESCRIBED (`_describe`) with
# MOJOLEARN_VALUE_STRIDED or-ed into its kind: tuples[i] is the descriptor's address (its words in `tuple`), the
# array kept alive with the call's values. The core admits and copies it once into its own form.
function _push_described!(v::_Named, key::String, kind::Integer, x::AbstractArray)
    d = _describe(x, key)
    push!(v.keep, d)
    rows = Int64(size(x, 1))
    cols = ndims(x) >= 2 ? Int64(size(x, 2)) : Int64(0)
    _push!(v, key, Int64(kind) | _VALUE_STRIDED; number = Float64(cols), integer = Int64(length(x)),
           tuple = d.words)
    return v
end

# ABI 14 (lane adapters2; core-params W9, WIRE_MOVE_CONTRACT.md A2): a NESTED Julia value (a param_grid, a Vector of
# Dicts, a Dict of mixed values, nested Vectors / Tuples) as ONE TREE value, laid out pre-order: per node two int64
# words (its kind | (its child count << 8); an INT's exact value, an ESTIMATOR's handle or an ARRAY's position in
# `arrays`), one double (a FLOAT's / BOOL's value) and one NUL-ended text (a TEXT's). A Dict's children are its
# entries, each a key node then its value node. `arrays` receives the arrays inside, in order, for the call's array
# block (nothing: an array inside is refused, the call has none). The core reads every node (JSON text, grid checks,
# group lifting). Layout only: one walk of the value.
# ABI 15 (lane adapters-thin, K5 row 6): `leaves` (digest(value) only: `_digest_call`) takes ANY Julia value with the four
# leaf kinds: bytes (a Vector{UInt8}: MOJOLEARN_TREE_BYTES, the raw bytes; the core writes the hex), an integer beyond Int64
# (MOJOLEARN_TREE_BIGINT, its decimal digits), an object (a DigestRecord or any Julia struct: MOJOLEARN_TREE_RECORD, its
# class name, then EVERY field as a key node and its value node; the core keeps the fields it counts) and any other value
# (MOJOLEARN_TREE_OTHER, its type's name); each numeric array (a Bool array too) is an ARRAY node, item k of `arrays`.
# The core writes the structure text (core/runtime_digest_value.mojo). (Deleted: `_digest_parts`, the encoder.)
function _pack_tree!(v::_Named, key::String, value; arrays = nothing, offset::Integer = 0, leaves::Bool = false)
    words, numbers, texts = Int64[], Float64[], UInt8[]
    # All three buffers use preorder. Emit the container's text slot before visiting its children.
    function container!(j, kind, count, name = "")
        words[2j + 1] = kind | (Int64(count) << 8)
        if !isempty(name)
            occursin('\0', name) && throw(ArgumentError("$key holds a text with a NUL character"))
            append!(texts, codeunits(name))
        end
        push!(texts, 0x00)
    end
    function node(x)  # driver-loop: over the value's nodes (its structure, never its array elements)
        j = length(numbers)
        push!(words, 0, 0)
        push!(numbers, 0.0)
        kind, exact, text, raw = Int64(0), Int64(0), "", nothing
        if x === nothing
            kind = _VALUE.None
        elseif x isa Bool
            kind = _VALUE.bool; numbers[end] = x ? 1.0 : 0.0
        elseif x isa Integer && typemin(Int64) <= x <= typemax(Int64)
            kind, exact = _VALUE.int, Int64(x); numbers[end] = Float64(x)
        elseif x isa Integer
            # (an integer beyond Int64: a BIGINT leaf of its digits, for a call and a digest alike: the header's one
            # form; was a TEXT node for a call)
            kind, text = _TREE_BIGINT, string(x)
        elseif x isa Real && (!leaves || x isa AbstractFloat)
            # (thin-g2 audit: for digest only an AbstractFloat is a float, as `_digest_parts` read it; a Rational or an
            # Irrational stays OTHER below)
            kind = _VALUE.float; numbers[end] = Float64(x)
        elseif x isa _TextLike
            kind, text = _VALUE.str, String(x)
        elseif !leaves && x isa MojolearnTensor
            # (lane w885) a session's tensor, told from a number: a function's argument, load_weights' pairs
            kind, exact = _TREE_TENSOR, x.id
        elseif !leaves && x isa _BlockItem
            # (lane w897) an array of a session's call, in the call's array block
            kind, exact = _TREE_ARRAY, x.place
        elseif !leaves && x isa AbstractEstimator
            # (digest reads a model as the struct it is, a RECORD below, as `_digest_parts` did)
            push!(v.nested, x)
            kind, exact = _VALUE.estimator, _live(x)
        elseif x isa AbstractDict || x isa NamedTuple
            container!(j, _TREE_DICT, length(x))
            for (k, e) in pairs(x)
                node(k isa Symbol ? String(k) : k)
                node(e)
            end
            return nothing
        elseif leaves && x isa AbstractVector{UInt8}
            # thin4-g2 (thin3-core, "MOJOLEARN_TREE_BYTES ... word 2 = its byte count + 1"): the bytes RAW, the core
            # writes their hex (the same digest). (Deleted: bytes2hex here.)
            kind, raw = _TREE_BYTES, x
        elseif !leaves && x isa Pair
            # (a fold given as train => test: a TUPLE of its two sides; digest reads a Pair as the struct it is)
            container!(j, _TREE_TUPLE, 2)
            node(first(x)); node(last(x))
            return nothing
        elseif x isa Tuple || (x isa AbstractVector && !(eltype(x) <: Number && arrays !== nothing))
            container!(j, x isa Tuple ? _TREE_TUPLE : _TREE_LIST, length(x))
            foreach(node, x)
            return nothing
        elseif !leaves && arrays === nothing && x isa AbstractMatrix{<:Number}
            # (lane w709: a matrix inside a nested value, metric_params = Dict("V" => V), is the LIST of its rows, as
            # Python's list of lists: this call has no array block; was refused here)
            container!(j, _TREE_LIST, size(x, 1))
            for r in eachrow(x)
                node(collect(r))
            end
            return nothing
        elseif x isa AbstractArray && (!leaves || eltype(x) <: Number)
            arrays === nothing && throw(ArgumentError("$key: an array inside a nested value is not taken by this call"))
            push!(arrays, x)
            kind, exact = _TREE_ARRAY, Int64(offset + length(arrays) - 1)   # (its position in the call's block)
        elseif leaves && x isa DigestRecord
            container!(j, _TREE_RECORD, length(x.fields), x.class)
            for (k, e) in x.fields
                node(k); node(e)
            end
            return nothing
        elseif leaves && isstructtype(typeof(x)) && !(x isa Number) && !(x isa AbstractArray)
            # a Julia struct is an object: its type's name and every field as Julia holds it (the core's object rule)
            T = typeof(x)
            container!(j, _TREE_RECORD, fieldcount(T), string(nameof(T)))
            for f in fieldnames(T)
                node(String(f)); node(isdefined(x, f) ? getfield(x, f) : nothing)
            end
            return nothing
        else
            # any other value: a TREE_OTHER leaf of its type's name, digest's or not; the core refuses it outside
            # digest's value in its words (src/capi/mojolearn_core_capi.mojo `_c_named_into`, the TREE_OTHER check).
            # (Deleted: Julia's own ArgumentError for such a value inside a nested one.)
            kind, text = _TREE_OTHER, string(nameof(typeof(x)))
        end
        if kind == _VALUE.str
            # thin2-g2 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): a TEXT node's word 2 is its UTF-8 byte
            # length + 1, so a text holding NUL reaches the core whole (the old encoder's "s<hex>;": the same digest)
            exact = Int64(ncodeunits(text) + 1)
        elseif raw !== nothing
            exact = Int64(length(raw) + 1)   # (a NUL among the bytes is kept: the core reads exactly that many)
        else
            # (a BIGINT / RECORD / OTHER text: digits or a type's name, NUL-ended)
            occursin('\0', text) && throw(ArgumentError("$key holds a text with a NUL character"))
        end
        raw === nothing ? append!(texts, codeunits(text)) : append!(texts, raw)
        push!(texts, 0x00)
        words[2j + 1] = kind
        words[2j + 2] = exact
    end
    node(value)
    n = length(numbers)
    push!(v.keep, numbers)
    _push!(v, key, _VALUE_TREE; integer = Int64(n), text = texts, tuple = numbers, handles = words)
    return v
end

# A TEXT COLUMN (ABI 16, lane w663, task L2): the items' UTF-8 bytes back to back and their n + 1 Int64 offsets, in
# one pass over the items (the buffer sized once from their byte counts; one zero byte after them, read by no offset,
# so the bytes' address is real for a column of empty texts). A NUL inside an item is an ordinary byte.
function _text_column(items)
    total = 0
    for e in items  # small-loop(the items' byte counts: the buffer sized once)
        total += ncodeunits(e isa Symbol ? String(e) : e)
    end
    bytes = Vector{UInt8}(undef, total + 1)
    offsets = Vector{Int64}(undef, length(items) + 1)
    offsets[1] = 0
    at = 0
    for (k, e) in enumerate(items)  # small-loop(one copy of each item's bytes, its end offset)
        units = codeunits(e isa Symbol ? String(e) : e)
        n = length(units)
        n > 0 && copyto!(bytes, at + 1, units, 1, n)
        at += n
        offsets[k + 1] = at
    end
    bytes[total + 1] = 0x00
    return bytes, offsets
end

# Calls f(n, keys, kinds, numbers, integers, texts, tuples, handles) with the C arrays of `v`, every buffer they
# point into kept alive for the call.
function _with_named(f, v::_Named)
    n = length(v.keys)
    keys = Vector{Ptr{UInt8}}(undef, n)
    texts = Vector{Ptr{UInt8}}(undef, n)
    tuples = Vector{Ptr{Float64}}(undef, n)
    handles = Vector{Ptr{Int64}}(undef, n)
    vk, vt, vu, vh, vn, vkeep = v.keys, v.texts, v.tuples, v.handles, v.nested, v.keep
    GC.@preserve vk vt vu vh vn vkeep begin
        for i in 1:n
            keys[i] = pointer(vk[i])
            t = vt[i]
            texts[i] = t === nothing ? Ptr{UInt8}(C_NULL) : pointer(t)
            u = vu[i]
            # an INTEGERS value's int64 elements travel in the same slot (the header: tuples[i] points at them)
            tuples[i] = u === nothing ? Ptr{Float64}(C_NULL) : Ptr{Float64}(pointer(u))
            h = vh[i]
            handles[i] = h === nothing ? Ptr{Int64}(C_NULL) : pointer(h)
        end
        return f(Int64(n), keys, v.kinds, v.numbers, v.integers, texts, tuples, handles)
    end
end

# The named values of keywords: a value not given (`_UNSET`) is not sent; `nothing` is sent as None. A keyword of
# positions goes as given, from 1: the core takes a 1-based state's method positions from its base (lane last-g2, core11
# `_call_named_body`; deleted: the `positions` argument and its per-value MOJOLEARN_VALUE_BASE1 mark, `_base1!`; lane
# del-g2: `_From1`, model[i]'s marked index, now a positions keyword of the core, core12).
function _keywords(@nospecialize(kwargs))  # (wave 10: once for every keyword set; a loop over a few named values)
    v = _Named()
    for (k, x) in pairs(kwargs)
        x isa _Unset && continue
        key = String(k)
        _pack!(v, key, x)
    end
    return v
end

# LENT VALUES (ABI 11, decision (q); capi/mojolearn_core.h MOJOLEARN_VALUE_LENT): every ARRAY value of a construction or
# of set_params! is offered lent for the state's life: its kind carries the flag and the buffer it points into is
# returned, by name, for the model to hold (`Estimator.lent`). ABI 15 (lane adapters-thin, K7 row 9): THE CORE ALONE
# DECIDES VIEW OR COPY (its size rule and its "keep": false params); no size is compared here. A Vector{Float64} the
# caller gave is that buffer (no copy); any other array is described (`_push_described!`) and the model holds the
# descriptor and its array. Do not modify an array a model was given. (Deleted: the 64-element rule, `_lent_params`.)
function _lend!(v::_Named)
    held = Dict{String,Any}()
    for i in eachindex(v.kinds)
        if v.kinds[i] == _VALUE.array
            v.kinds[i] |= _VALUE_LENT
            held[v.keys[i]] = v.tuples[i]
        elseif v.kinds[i] == (_VALUE.array | _VALUE_STRIDED)
            # ABI 15 (lane wiring-core; parity-large-b PW-4, as Python's `lend`): a DESCRIBED array (a Vector{Float32},
            # an NN block's state piece) is offered LENT too; the core keeps a dense float32 one as a VIEW of this
            # memory for the state's life (the NN_BLOCK constructions) and copies any other. PINNED: the model holds
            # the descriptor and the array it describes (`_Desc.keep`: the caller's own array, or the one laid-out
            # copy); Julia's collector never moves an array, so holding it keeps the address valid. Do not modify or
            # resize an array a model was given.
            words = v.tuples[i]
            d = findfirst(e -> e isa _Desc && e.words === words, v.keep)  # (the call's few described values)
            d === nothing && continue
            v.kinds[i] |= _VALUE_LENT
            held[v.keys[i]] = v.keep[d]
        end
    end
    return held
end

# ---- POSITIONS (orchestrator decision, audit-a3-r SHARED NEED 3; lane wiring-core: NO ADAPTER SHIFTS AN INDEX): row /
# column / node positions count from 0 in the core and from 1 in Julia; the LIBRARY applies the base. Out: every model
# is made with mojolearn_estimator_index_base(state, 1) (`_model`) and every function call sends "__index_base__" 1, so
# positions arrive 1-based, and "no position" is the core's -1 in every base (Andrew, 2026-12-09, decided item 4):
# read as written (thin6-g2: `_from0`, its map of the none to `nothing`, is deleted). In: a value of positions is sent
# as given, from 1 (-1: the core's none); the core takes the positions of a construction, set_params!, a method's
# keywords and a function's values from the base (lane last-g2: the per-value MOJOLEARN_VALUE_BASE1 mark of a method
# keyword, `_base1!`, deleted). A Bool (a mask) is not a position and is passed as it is. `model[i]`'s index is such a
# keyword too (core12: ParameterGrid `ind` "positions"; lane del-g2 deleted `_From1`, its MOJOLEARN_VALUE_BASE1 mark).

# ---- construction

# THE ESTIMATOR TABLE (adapters-dedup PLAN Layer 2, lane thin-g2): src/estimators_generated.jl writes every estimator
# whose constructor is the plain one as ONE ROW of `_ESTIMATOR_ROWS`, and this defines, at load (precompile), exactly
# what the per-estimator lines defined before: `const <Julia name> = Estimator{:<Class>}` with its docstring, the keyword
# constructor (every keyword `_UNSET`, a required one too: the core decides; `kwargs...` passed on for the core to refuse
# in Python's words), `_param_names`, `_attribute_names`, `_methods`, the export, and each PLAIN method (a `_apply` /
# `_fit!` of the data arguments: X required, optional or none, y = nothing, sample_weight = nothing, then the keywords).
# A row is (type, Julia name, docstring, ((keyword, param name, required), ...), attribute names, method names,
# ((function, slot, X form 0 none / 1 X / 2 X = nothing, y, sample_weight, fit, send y, Base), ...)). Every other
# constructor and method form stays written out in the generated file. Serial by nature: one pass over the rows at load,
# each a few definitions (no data).
# lane thin4-g2 (docs once): a row's docstring is its String, or (head, places, tail) with its keyword lines stored once
# in the generated `_KW_DOCS` (the line of a parameter every estimator shares: device, numeric_mode, n_jobs, ...),
# composed here into exactly the text the row held before: head, the lines joined by newlines, tail.
_row_doc(doc::AbstractString, kw_docs) = doc
_row_doc(doc::Tuple, kw_docs) = string(doc[1], join((kw_docs[k] for k in doc[2]), '\n'), doc[3])

function _define_estimators(rows, kw_docs = String[])
    for (T, J, doc0, params, attrs, mnames, defs) in rows  # driver-loop: over the estimators (once, at load)
        doc = _row_doc(doc0, kw_docs)
        # every keyword defaults to `_UNSET` (not sent): whether a parameter Python requires may be left out, and when
        # it is refused, is the core's (GridSearchCV without param_grid is refused at its fit, in scikit-learn's words);
        # a required Julia keyword was the adapter's own check, an UndefKeywordError before the core (wave 2: 4 Julia
        # member cases, GridSearchCV's param_grid, OneVsRestClassifier's estimator). The schema's flag stays in the
        # rows for the docstring.
        kws = Any[Expr(:kw, k, :_UNSET) for (k, _, _) in params]
        push!(kws, Expr(:..., :kwargs))
        given = isempty(params) ? :(NamedTuple()) : Expr(:tuple, (Expr(:(=), k, k) for (k, _, _) in params)...)
        names = Tuple(String(n) for (_, n, _) in params)
        Core.eval(@__MODULE__, :(const $J = $T))
        Core.eval(@__MODULE__, Expr(:(=), Expr(:call, Expr(:(::), Expr(:curly, :Type, T)), Expr(:parameters, kws...)),
                                    :(_construct($T, $given, kwargs))))
        Core.eval(@__MODULE__, :(_param_names(::Type{$T}) = $names))
        Core.eval(@__MODULE__, :(_attribute_names(::Type{$T}) = $(QuoteNode(attrs))))
        Core.eval(@__MODULE__, :(_methods(::Type{$T}) = $(Tuple(String(m) for m in mnames))))
        Core.eval(@__MODULE__, :(@doc $doc $J))
        Core.eval(@__MODULE__, Expr(:export, J))
        for (f, slot, x, y, w, fit, send_y, base) in defs  # driver-loop: over the estimator's plain methods
            args = Any[Expr(:(::), :model, J)]
            x == 1 && push!(args, :X)
            x == 2 && push!(args, Expr(:kw, :X, :nothing))
            y && push!(args, Expr(:kw, :y, :nothing))
            mkws = Any[]
            w && push!(mkws, Expr(:kw, :sample_weight, :nothing))
            push!(mkws, Expr(:..., :kwargs))
            call = Expr(:call, fit ? :_fit! : :_apply, :model, slot, x > 0 ? :X : :nothing, send_y ? :y : :nothing,
                        w ? :sample_weight : :nothing, :kwargs)
            fname = base ? Expr(:., :Base, QuoteNode(f)) : f
            Core.eval(@__MODULE__, Expr(:(=), Expr(:call, fname, Expr(:parameters, mkws...), args...), call))
            if base && x == 1
                # Base's own methods of the name take (f, ::Array) and (f, ::AbstractArray) (Base.filter): against
                # (model::J, X) each is the more specific in one argument, so filter(kalman, X) was ambiguous (wave 2,
                # 8 Julia member cases). The same call typed X::AbstractArray and X::Array is more specific in both.
                for T in (:AbstractArray, :Array)  # driver-loop: over two argument types (once, at load)
                    targs = copy(args)
                    targs[2] = Expr(:(::), :X, T)
                    Core.eval(@__MODULE__, Expr(:(=), Expr(:call, fname, Expr(:parameters, mkws...), targs...), call))
                end
            end
        end
    end
    return nothing
end

# A new state of estimator N from the given values (keywords not given are not sent: the core's defaults hold;
# `nothing` is None; `extra`: names the constructor has no keyword for, passed on so the core refuses them in
# Python's words), in ONE C call (ABI 14, lane adapters2; core-state row 28: mojolearn_estimator_new_with_block): the
# construction's ARRAY BLOCK (`block`: key => array pairs, a key "" for the declared order; the core hands it to the
# methods the schema delivers it to: a block's named weights, a dict form's arrays), the arrays the model KEEPS
# (`held`: an optimizer's params, the caller's own arrays the core writes in place; torch's list of group dicts is ONE
# TREE value of `held_name` whose arrays are the block's, `lift` the class the core lifts each group into) and the data a
# class fits on at construction (`x`: WaveletPacket(data); a fit that reads its arrays: `block`). A param_grid and a
# JSON-text param's nested value go as ONE TREE value each (`_tree_params`; core-params rows 11, 18: the core checks
# the grid and writes the JSON). (Deleted: `_construct_with`, `_bind_held`, `_deliver_named`, `_construct_input`,
# `_grids!`: the second and third calls of a construction and the grid's entry-by-entry checks.)
_construct(::Type{Estimator{N}}, given::NamedTuple, extra; kw...) where {N} =
    _construct_any(Estimator{N}, String(N), _tree_params(Estimator{N}), given, extra; kw...)

# (wave 10: the body once for every class and every keyword set: the class, its name and its tree params are values)
function _construct_any(@nospecialize(T::Type), cls::String, @nospecialize(trees), @nospecialize(given::NamedTuple),
                        @nospecialize(extra);
                        entry::Union{Nothing,String} = nothing, block = nothing, x = nothing,
                        held = _UNSET, held_name::String = "", lift = nothing, fits::Bool = false)
    # lane wire-gen (C56): a NAMED CONSTRUCTOR makes a state of N by the entry's name ("BpeTokenizer.from_files"),
    name = entry === nothing ? cls : entry
    v = _Named()
    params = Pair{Symbol,Any}[]
    arrays = Pair{String,Any}[(block === nothing ? () : block)...]  # (the splat is of the whole choice: `a ? b : c...` splats only c, outside a call)
    keep = Any[]
    if !(held isa _Unset)
        # the kept arrays: a list of group dicts is ONE TREE value (its arrays the block's), else the arrays as given
        push!(params, Symbol(held_name) => held)
        groups = held isa AbstractVector && !isempty(held) && all(g -> g isa AbstractDict || g isa NamedTuple, held)
        if lift !== nothing && groups
            tree = Any[]
            _pack_tree!(v, held_name, held; arrays = tree, offset = length(arrays))
            append!(arrays, ("" => a for a in tree))
            for g in held  # driver-loop: over the groups (a few, once at construction)
                p = get(g, g isa NamedTuple ? :params : "params", Any[])
                append!(keep, p isa AbstractVector && !(eltype(p) <: Number) ? p : Any[p])
            end
        else
            items = held isa AbstractVector && !(eltype(held) <: Number) ? collect(Any, held) : Any[held]
            append!(keep, items)
            append!(arrays, ("" => a for a in items))
        end
    end
    for (k, xv) in pairs(given)
        xv isa _Unset && continue
        push!(params, k => xv)
        key = String(k)
        if key in trees && (xv isa AbstractDict || xv isa NamedTuple || xv isa AbstractVector || xv isa Tuple)
            _pack_tree!(v, key, xv)
        else
            _pack!(v, key, xv)
        end
    end
    for (k, xv) in pairs(extra)
        push!(params, Symbol(k) => xv)
        _pack!(v, String(k), xv)
    end
    # lane thin8-g2 (capi-root2 J3): the construction's positions are given from 1: the reserved "__index_base__" 1 (as
    # every function call sends it); the core takes 1 off the schema's position params once (-1 "no position" kept)
    # and the state answers its positions from 1. (Deleted: `_base1!` per position param at construction.)
    _pack!(v, "__index_base__", 1)
    lent = _lend!(v)
    family = Ref{Int64}(-1)
    state = Ref{Int64}(0)
    # a construction takes no lock ("THREADS": the state table locks itself); a nested model passed here is read during
    # the call, so it is not used by another task meanwhile (the caller's, as the header says)
    if isempty(arrays) && x === nothing
        _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
            rc = ccall(_fp_estimator_new_with_handles[], Int64,
                       (Cstring, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                        Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Ptr{Int64}, Ptr{Int64}),
                       name, n, keys, kinds, numbers, integers, texts, tuples, handles, family, state)
            _check("estimator_new", rc)
        end
    else
        built = [_function_array(last(p), isempty(first(p)) ? "array" : first(p)) for p in arrays]
        akeys = String[first(p) for p in arrays]
        named_keys = any(!isempty, akeys)
        adata = Any[b[1] for b in built]
        aranks = Int64[b[2] for b in built]
        ashapes = Vector{Int64}[b[3] for b in built]
        adtypes = Int64[b[4] for b in built]
        xa = x === nothing ? _NO_ARR : _array_arg(x, "data")
        xd = xa.data
        GC.@preserve akeys adata ashapes aranks adtypes xd begin
            kp = Ptr{UInt8}[pointer(k) for k in akeys]
            dp = Ptr{Cvoid}[_data_ptr(d) for d in adata]
            sp = Ptr{Int64}[pointer(s) for s in ashapes]
            na = Int64(length(akeys))
            GC.@preserve kp dp sp begin
                _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
                    rc = ccall(_fp_estimator_new_with_block[], Int64,
                               (Cstring, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                                Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64, Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64},
                                Ptr{Ptr{Int64}}, Ptr{Int64}, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Int64}, Ptr{Int64}),
                               name, n, keys, kinds, numbers, integers, texts, tuples, handles, na,
                               na > 0 && named_keys ? kp : C_NULL, na > 0 ? dp : C_NULL, na > 0 ? aranks : C_NULL,
                               na > 0 ? sp : C_NULL, na > 0 ? adtypes : C_NULL, _ptr(xa), xa.rows, xa.cols, xa.dtype,
                               family, state)
                    _check("estimator_new", rc)
                end
            end
        end
    end
    m = _model(T, state[], family[], params)                # from here the state is freed once, whatever follows
    merge!(m.lent, lent)                                    # the lent buffers live as long as the model
    isempty(keep) || setfield!(m, :held, keep)
    # (a class that fits on its data at construction is fitted: the core ran that fit in the same call)
    m.fitted = fits
    return m
end

"""
    from_framework(framework, model, mode; kwargs...)

A model made from another framework's model description: `framework` "parsnip" (tidymodels' `model`, such as
"logistic_reg", and `mode`, such as "classification"), its main arguments by that framework's names and its engine
arguments by the estimator's, as keywords. The core chooses the estimator and converts the arguments; the model is of
the class the core names.
"""
function from_framework(framework::AbstractString, model::AbstractString, mode::AbstractString; kwargs...)
    # lane thin9-g2 (mrun2-g2: the `framework` word had no Julia entry): ONE mojolearn_estimator_new_framework, the
    # values packed as every construction's; the class read from the state the core made
    v = _Named()
    params = Pair{Symbol,Any}[]
    for (k, x) in pairs(kwargs)
        x isa _Unset && continue
        push!(params, Symbol(k) => x)
        _pack!(v, String(k), x)
    end
    lent = _lend!(v)
    family, state = Ref{Int64}(-1), Ref{Int64}(0)
    _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
        _check("estimator_new_framework",
               ccall(_fp_estimator_new_framework[], Int64,
                     (Cstring, Cstring, Cstring, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64},
                      Ptr{Ptr{UInt8}}, Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Ptr{Int64}, Ptr{Int64}),
                     framework, model, mode, n, keys, kinds, numbers, integers, texts, tuples, handles, family, state))
    end
    m = _model(Estimator{_state_class_name(state[])}, state[], family[], params)
    merge!(m.lent, lent)
    return m
end

# (lane adopt-jl-lean, core-forms B3: `_grid_of`, the grid's TREE read back by a second call per getindex / iterate so
# its candidate positions could be looked up, is deleted: the core answers each candidate as its values, `_candidates`)

# A construction value of a "delivered" param (the manifest's "delivered_by": a dict form of named arrays, or one
# array) as (the value sent at NEW: not sent, the block's key => array pairs); any other value as (itself, no block).
# ABI 15 (lane adapters-thin, K7 row 35): the arrays go AS GIVEN, the named block; the core counts and delivers them.
# (Deleted: the Dict of element counts sent as the param's value.)
# (wave 17, julia.log p3lm2_refusals / p1c2 trainer: "LanguageModelTrainer.__init__() missing 1 required
# positional argument: 'parameters'": the value at NEW is the DICT naming what the block holds, each name its element
# count, as python_capi `_delivered_block` sends it (an array: {key: its length}); it was left unset, so the core saw
# no parameters. Layout only: names and sizes.)
function _delivered(value, key::String)
    (value isa AbstractDict || value isa NamedTuple) &&
        return (Dict{String,Any}(String(k) => length(a) for (k, a) in pairs(value)), _named_block(value))
    value isa AbstractArray && return (Dict{String,Any}(key => length(value)), Pair{String,Any}[key => value])
    return (value, nothing)
end

# (adapters3, wire6 W6-4: `_deliver!`, the second delivering call, deleted: mojolearn_estimator_new_with_block delivers
# the construction's block to the "delivered_by" method itself)

# The named arrays of a "construct_with" param (a Dict / NamedTuple of arrays by name) as the block's pairs.
_named_block(arrays) = arrays === nothing || arrays isa _Unset ? nothing :
                       Pair{String,Any}[String(k) => a for (k, a) in pairs(arrays)]

# The data of a class whose fit reads its arrays at construction (BatchFeed(batches)): one block entry per item under
# the fit's array name.
_input_block(name::String, data) = Pair{String,Any}[name => a for a in
                                                    (data isa AbstractVector && !(eltype(data) <: Number) ? data :
                                                     Any[data])]

# (lane thin8-g2, core8 g2 #5: `tuple_texts`, a list of tuples as "\x1f"-joined TEXTS, is deleted: a list of tuples is
# a nested value, ONE TREE (`_pack!`'s last branch), which the core decodes.)

# (lane adopt-jl-lean, core-forms B1: `_dict_attribute`, a float vector zipped with the manifest's "dict_keys", is
# deleted: the core answers a mapping container itself (lane thin7-core) and no class marks dict_keys today)

# A record value for digest(value) (a Python object of the class `class` with these fields): the TREE's RECORD node
# (`_pack_tree!` with `leaves`). Any Julia struct is a record of its type's name and fields too.
struct DigestRecord
    class::String
    fields::Vector{Pair{String,Any}}
end

# ABI 15 (lane adapters-thin, K5 row 6; plan `tree_filled`): THE CALL OF digest(value). A numeric array of Float32 /
# Float64 / Int32 / Int64 goes as the `source` array itself; any other value as ONE TREE under the `structure` param
# (`_pack_tree!` with the four leaf kinds), its numeric arrays the `items` array list (an ARRAY node's word is its item
# index). The core writes the structure text. (Deleted: `_digest_parts`, the structure encoder.)
function _digest_call(f, value, source::String, structure::String, items::String, kwargs)
    # (lane w669, task L2 (B): a vector of strings goes as the `source` array too, a TEXT array packed once by
    # `_function_array`: the core's text digest, the same 64 hex digits as Python's digest of the same list; the
    # element type decides, no per-item test)
    (value isa AbstractArray{<:Union{Float32,Float64,Int32,Int64}} || value isa AbstractVector{<:AbstractString}) &&
        return _function_call(f, NamedTuple{(Symbol(source),)}((value,)), NamedTuple(), kwargs)
    return _function_call(f, NamedTuple(), NamedTuple(), kwargs; tree = (structure, items, value))
end

# The kind's capability mask (its MOJOLEARN_CAN_NOTICES bit is read by the calls): a metadata read the core takes no
# lock for (core/process_lock.mojo), once per construction, clone, load and set_params!.
function _read_mask!(@nospecialize(m::Estimator))
    mask = Ref{Int64}(0)
    rc = ccall(_fp_member_capabilities[], Int64, (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               m.family, m.handle, mask, C_NULL, C_NULL)
    _check("member_capabilities", rc)
    m.mask = mask[]
    return m
end

# (lane adopt-jl-lean, core-forms B3: `_grid_candidate`, a candidate's positions looked up into the grid's values, is
# deleted: the core answers the values, `_candidates`)

# ---- arrays (THE COPY RULE; ABI 14, lane adapters2: core-admission rows 1-3)
#
# Every array is DESCRIBED (`_describe`), never copied here: its address, dtype word, rank, extents and byte strides in
# one mojolearn_strided, passed where the array goes with MOJOLEARN_LAYOUT_STRIDED. The core takes a dense one of a
# dtype it reads by pointer (a Matrix column-major, a PermutedDimsArray(M, (2, 1)) row-major, a dense Vector), converts
# any other (another eltype: Bool, Float16, Int8, Int16, UInt16, UInt32, UInt64, complex; a strided view) once, and
# refuses a rank in its words (lane last-g2: the dense pointer beside it deleted). An array with no strided memory of
# its own (a range, a BitArray, a lazy or sparse matrix without the extension) is laid out once by `collect` (its own
# eltype: that is its layout, as numpy.asarray is a Python list's). A Julia DateTime array is described as it is:
# MOJOLEARN_DTYPE_DATETIME milliseconds from Rata Die day 0 (MOJOLEARN_STRIDED_EPOCH_RATA_DIE); the core shifts the
# epoch once (lane adapters-cost round 2: `_ns` deleted). (Deleted: the Float64 / Int64 / row-major copies, the
# "must be a matrix" refusals, the rank-3 permuting copy.)

# (the sparse extension's dtype words of its vectors)
_code(::Type{Float32}) = _DTYPE_F32
_code(::Type{Float64}) = _DTYPE_F64
_code(::Type{Int32}) = _DTYPE_I32
_code(::Type{Int64}) = _DTYPE_I64

# The core's dtype word of an element type (THE ONE dtype table and ABI 14's BOOL .. U64), or -1: no word.
_dword(::Type{Float32}) = _DTYPE_F32
_dword(::Type{Float64}) = _DTYPE_F64
_dword(::Type{Int32}) = _DTYPE_I32
_dword(::Type{Int64}) = _DTYPE_I64
_dword(::Type{UInt8}) = _DTYPE_U8
_dword(::Type{Float16}) = _DTYPE_F16
_dword(::Type{UInt32}) = _DTYPE_U32
_dword(::Type{Int8}) = _DTYPE_I8
_dword(::Type{ComplexF32}) = _DTYPE_C64
_dword(::Type{ComplexF64}) = _DTYPE_C128
_dword(::Type{Bool}) = _DTYPE_BOOL
_dword(::Type{Int16}) = _DTYPE_I16
_dword(::Type{UInt16}) = _DTYPE_U16
_dword(::Type{UInt64}) = _DTYPE_U64
_dword(::Type{T}) where {T} = _is_bf16(T) ? _DTYPE_BF16 : Int64(-1)

# ONE mojolearn_strided descriptor (22 int64 words: data, dtype, rank, unit, flags, count, extents[8], strides[8]) and
# the array it describes (kept alive with it: a call's GC.@preserve of the descriptor keeps both).
struct _Desc
    words::Vector{Int64}
    keep::Any
end
_data_ptr(d::_Desc) = Ptr{Cvoid}(pointer(d.words))

function _describe(A::AbstractArray, arg::AbstractString)
    unit = Int64(-1)
    flags = Int64(0)
    if eltype(A) <: Dates.DateTime
        # a DateTime array AS JULIA HOLDS IT (lane adapters-cost round 2): its Int64 milliseconds from Rata Die day 0,
        # described with MOJOLEARN_STRIDED_EPOCH_RATA_DIE; the core shifts the epoch once (was `_ns`: a mapped copy
        # and the epoch arithmetic here)
        code, unit, flags = _DTYPE_DATETIME, Int64(8), _STRIDED_EPOCH_RATA_DIE
    else
        code = _dword(eltype(A))
    end
    code < 0 && throw(ArgumentError("$arg holds elements of type $(eltype(A)), which the core does not read " *
                                    "(numbers, Bools or DateTimes)"))
    s = _strides(A)
    if s === nothing
        A = collect(A)                    # no strided memory of its own (a range, a BitArray, a lazy array): laid out
        s = strides(A)
    end
    N = ndims(A)
    N > _RANK_MAX && throw(ArgumentError("$arg has $N dimensions; an array has at most $_RANK_MAX"))
    w = zeros(Int64, _STRIDED_WORDS)
    w[1] = reinterpret(Int64, UInt64(UInt(_data_ptr(A))))
    w[2], w[3], w[4], w[5], w[6] = code, Int64(N), unit, flags, Int64(unit >= 0 ? 1 : 0)
    item = Int64(sizeof(eltype(A)))
    for k in 1:N
        w[6 + k] = Int64(size(A, k))
        w[14 + k] = Int64(s[k]) * item
    end
    if length(A) == 0
        # (wave 17, julia.log p3xnb_svgp_inducing_empty: an EMPTY array's Julia strides hold a zero, (1, 0) for 0 x 3,
        # read as a broadcast axis and the array as 1-D shape (0,): its strides are the dense column-major ones of its
        # extents, each extent at least 1, as numpy lays out an empty array. Nothing is read through them.)
        acc = item
        for k in 1:N
            w[14 + k] = acc
            acc *= max(Int64(size(A, k)), Int64(1))
        end
    end
    return _Desc(w, A)
end

# A described argument: rows, cols as the call reads them (rank 3: n rows of t * f columns). ABI 15 (lane adapters-thin,
# K7 row 22): a rank-3 X is ONE strided descriptor of rank 3 for the fit, the call and (lane behind-c-b, E2) the form
# ask (the core reads its steps from it).
function _described(A::AbstractArray, arg::AbstractString)
    d = _describe(A, arg)
    N = ndims(A)
    rows = N >= 1 ? Int64(size(A, 1)) : Int64(1)
    cols = N >= 3 ? Int64(size(A, 2) * size(A, 3)) : N >= 2 ? Int64(size(A, 2)) : Int64(1)
    # (copied: `_describe` laid the array out once, so the descriptor is not of the caller's memory: `_inout`)
    return _Arr(d, rows, cols, _LAYOUT_STRIDED, d.keep !== A, Int64(N))
end

function _type(code::Integer)
    code == _DTYPE_F32 && return Float32
    code == _DTYPE_F64 && return Float64
    code == _DTYPE_I32 && return Int32
    code == _DTYPE_I64 && return Int64
    return UInt8
end

# What one array argument hands the core: the Julia object read (the caller's array, its descriptor, or the one packed
# buffer of text labels), its shape, its dtype word and its rank as the caller holds it.
struct _Arr
    data::Any
    rows::Int64
    cols::Int64
    dtype::Int64
    copied::Bool
    rank::Int64
end
_Arr(data, rows, cols, dtype, copied) = _Arr(data, rows, cols, dtype, copied, Int64(2))
const _NO_ARR = _Arr(nothing, 0, 0, _DTYPE_F32, false, 0)
const _CORE_CODES = (_DTYPE_F32, _DTYPE_F64, _DTYPE_I32, _DTYPE_I64)  # (an output's: `_form_array`, attributes)

_data_ptr(::Nothing) = C_NULL
# lane w675a (capi/mojolearn_core.h: "a given array of zero elements uses any non-NULL address"; NULL is an absent
# one): Julia does not promise what `pointer` of an empty array is (an empty Memory's address may be NULL), so a given
# array of no elements points at this module's eight zero bytes, which the core never reads (it reads no element of an empty
# array). The ONE rule of the runtime's array packer; one isempty test per array per call.
const _EMPTY_GIVEN = UInt64[0]  # (eight aligned bytes, as Go's emptyGiven)
_data_ptr(A::Array) = isempty(A) ? Ptr{Cvoid}(pointer(_EMPTY_GIVEN)) : Ptr{Cvoid}(pointer(A))
_data_ptr(A::AbstractArray) = isempty(A) ? Ptr{Cvoid}(pointer(_EMPTY_GIVEN)) :
                              Ptr{Cvoid}(Base.unsafe_convert(Ptr{eltype(A)}, A))
# a permutation moves no element: its first element is its parent's first (the parent kept alive through A)
_data_ptr(A::PermutedDimsArray) = _data_ptr(parent(A))
# called inside the GC.@preserve of `a.data` only
_ptr(a::_Arr) = _data_ptr(a.data)

# The strides of an array that has a pointer (the strided-array interface), else nothing. Both are asked: Base's
# fallback `unsafe_convert(Ptr{T}, ::AbstractArray{T})` exists for every array and raises, so `hasmethod` proves
# nothing; an array whose pointer or strides raise is copied once.
function _strides(X::AbstractArray)
    X isa DenseArray && return strides(X)
    return try
        Base.unsafe_convert(Ptr{eltype(X)}, X)
        strides(X)
    catch
        nothing
    end
end
# A PermutedDimsArray (the row-major form of a Matrix) has strides when its parent has a pointer. The generic probe
# above did not answer it on the Julia 1.13 run (the row-major X of test/runtests.jl "arrays" was copied; Base's
# `unsafe_convert(Ptr{T}, ::PermutedDimsArray)` is not what ccall uses since the cconvert / unsafe_convert split), so
# it is asked of its parent here, without raising; its pointer is its parent's (_data_ptr).
_strides(X::PermutedDimsArray) = _strides(parent(X)) === nothing ? nothing : strides(X)

# An array argument: DESCRIBED, always (`_described`; lane last-g2, py-thin's one form): the core admits a dense array of
# a dtype it reads BY POINTER from the descriptor (a column-major matrix with its layout bit, as the old dense pointer
# went), converts any other once, and refuses a rank or a dtype in its words. A number is a rank-0 array and a Tuple its
# elements (their layout); any other value has no memory to describe and is refused here. (Deleted, lane last-g2: the
# dense-pointer branch beside the describer, its `accept` dtypes and `ranks`, which core11 made unnecessary: X of any
# rank, y, sample_weight, a block entry, a label set and a function array are all admitted from their descriptor.)
function _array_arg(A, arg::AbstractString)
    # lane w687 (L4; ABI 17): an owned DLPack tensor goes AS ITSELF (the direct form); one type test for any other array
    # (lane w691: `DLPackTensor`, the tensor described by the deleted mojolearn_dlpack_describe, deleted)
    A isa DLPackOwner && return _Arr(_DirectHold(A), 1, 1, _direct_word(A), false, Int64(0))
    A isa DLPackOut && return _Arr(_DirectHold(A.tensor), 1, 1, _direct_word(A.tensor) | _ARRAY_INOUT, false, Int64(0))
    A isa Number && (A = fill(A))
    A isa Tuple && (A = collect(A))
    A isa AbstractArray || throw(ArgumentError("$arg must be an array; got $(typeof(A))"))
    return _described(A, arg)
end

_weights_arg(w) = _array_arg(w, "sample_weight")

# ---- lane interchange (capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE")

# (Deleted, lane w691, ABI 17: `DLPackTensor`, the tensor DESCRIBED by the deleted mojolearn_dlpack_describe, its
# `_DLPackHold` / `_dlpack_arr` and its `dlpack_free`: a second way in beside DLPackOwner's direct form, which every
# array argument, a function's included, now takes.)

"""
    DLPackOwner(managed::Ptr{Cvoid}; versioned = false)

Owns one DLPack tensor (a `DLManagedTensor *`; with `versioned` a `DLManagedTensorVersioned *`) and calls its deleter
exactly once: at `close(t)`, or by its finalizer when it is collected unclosed.

- In: pass it where an array goes (a Program's `run_torch` / `run` on CUDA / ROCm tensors, a fit's X, a function's
  array). The tensor goes as itself and Mojolearn's core reads its device, type and shape, refusing in its words what
  it cannot read. `dlpack_out(t)` gives a run's own output array, which the core writes, after the inputs, one per
  program output (`io_layout`'s `outputs` rows give their shapes). [`dlpack_lend`](@ref) makes one over a Julia array.
- Out: a run's device output (`output0`, ...) is a `DLPackOwner` over the core's export (CUDA or ROCm memory, no copy).
- To a framework: `release!(t)` gives the raw pointer to a DLPack consumer (CUDA.jl / AMDGPU.jl arrays through
  DLPack.jl's wrapping of a managed tensor), which then calls the deleter; the owner is disarmed.

Synchronization: give the run the producer's stream (its `stream` keyword, the CUDA / HIP stream handle as an integer;
the core waits on it before it reads), or synchronize first (`CUDA.synchronize()`) and give 0.
"""
mutable struct DLPackOwner
    managed::Ptr{Cvoid}
    versioned::Bool
    # lane w691: a lent tensor's host array (`dlpack_lend`), kept reachable while the tensor lives; nothing otherwise
    keep::Any
    function DLPackOwner(managed::Ptr{Cvoid}; versioned::Bool = false)
        t = new(managed, versioned, nothing)
        finalizer(_dlpack_owner_free!, t)
        return t
    end
end

"""
    dlpack_lend(A::AbstractArray; versioned = false) -> DLPackOwner

A CPU DLPack tensor over the Julia array `A`'s own memory (kDLCPU, its strides as Julia holds them), made by Mojolearn's
core with no copy and owned by the answer: `close(t)` (or its finalizer) calls the tensor's deleter exactly once. The
owner keeps `A` reachable while the tensor lives. Give it where an array goes, as any `DLPackOwner`. Text, date-time
and 4-byte logical arrays are refused in the core's words.
"""
function dlpack_lend(A::AbstractArray; versioned::Bool = false)
    # lane w691 (ABI 17; header "DLPACK AND THE ARROW C DATA INTERFACE", OUT): the core writes the tensor
    # (mojolearn_dlpack_lend), never this runtime; no release callback (the owner keeps `A`)
    d = _describe(A, "array")
    out = Ref{Int64}(0)
    rc = GC.@preserve d A ccall(_fp_dlpack_lend[], Int64, (Ptr{Int64}, Int64, Ptr{Cvoid}, Ptr{Cvoid}, Ref{Int64}),
                                pointer(d.words), versioned ? _DLPACK_VERSIONED : Int64(0), C_NULL, C_NULL, out)
    _check("dlpack_lend", rc)  # (lane w691a: named as every _check names its entry)
    t = DLPackOwner(Ptr{Cvoid}(UInt(out[])); versioned = versioned)  # (as result_dlpack's owner below)
    t.keep = (A, d)  # A and its descriptor (with any one layout `_describe` made) reachable while the tensor lives
    return t
end

function _dlpack_owner_free!(t::DLPackOwner)
    if t.managed != C_NULL
        p, t.managed = t.managed, C_NULL
        ccall(_fp_dlpack_free[], Int64, (Ptr{Cvoid}, Int64), p, t.versioned ? _DLPACK_VERSIONED : Int64(0))
    end
    return nothing
end

Base.close(t::DLPackOwner) = _dlpack_owner_free!(t)

"""
    release!(t::DLPackOwner) -> Ptr{Cvoid}

Hand the managed tensor to a DLPack consumer (it calls the deleter) and disarm the owner.
"""
release!(t::DLPackOwner) = (p = t.managed; t.managed = C_NULL; p)

"""
    dlpack_out(t::DLPackOwner)

`t` as a run's own output array, written by the core (`MOJOLEARN_ARRAY_INOUT`).
"""
struct DLPackOut
    tensor::DLPackOwner
end
dlpack_out(t::DLPackOwner) = DLPackOut(t)

_direct_word(t::DLPackOwner) = _LAYOUT_DLPACK | (t.versioned ? _DLPACK_VERSIONED : Int64(0))

# the owned tensor as a call's array: its own address (the core describes it); the owner stays referenced by the
# call's `_Arr`, so the finalizer cannot run during the call
struct _DirectHold
    tensor::DLPackOwner
end
_data_ptr(h::_DirectHold) = h.tensor.managed

"""
    ArrowColumn(array::Ptr{Cvoid}, schema::Ptr{Cvoid})

One Arrow C data interface chunk (`struct ArrowArray *`, `struct ArrowSchema *` of its producer), a column of a table
(a NamedTuple of columns) given as X or a fit's eval_set X: passed through to the core, which reads
numbers in place where it can, a fixed-size list as a matrix, and strings and dictionaries as GradientBoosting's
categories. Both structs stay yours: release them once after the call with [`arrow_release`](@ref).
"""
struct ArrowColumn
    array::Ptr{Cvoid}
    schema::Ptr{Cvoid}
end

Base.length(c::ArrowColumn) = c.array == C_NULL ? 0 : Int(unsafe_load(Ptr{Int64}(c.array)))  # the length word

"""
    arrow_release(c::ArrowColumn)

Call the Arrow array's and schema's release callbacks once each (a released struct is left alone).
"""
arrow_release(c::ArrowColumn) =
    (ccall(_fp_arrow_release[], Int64, (Ptr{Cvoid}, Ptr{Cvoid}), c.array, c.schema); nothing)

# A SPARSE X (ABI 10, decision (g); capi/mojolearn_core.h `mojolearn_sparse`): one borrowed descriptor of twelve 8-byte
# words (fifteen with MOJOLEARN_SPARSE_COUNTED, ABI 15: the extension always sets it and the three counts), passed where the dense pointer goes with x_dtype MOJOLEARN_LAYOUT_SPARSE. Julia's standard sparse matrix is
# SparseArrays' (an optional integration: ext/MojolearnSparseArraysExt.jl adds `_sparse_descriptor` for a
# SparseMatrixCSC, CSC, and for its transpose, CSR; indices from 1: MOJOLEARN_SPARSE_ONE_BASED). Its arrays are passed
# by pointer, never copied, and kept alive through the call by `keep`.
struct _Sparse
    layout::Int64
    rows::Int64
    cols::Int64
    nnz::Int64
    data::Ptr{Cvoid}
    data_dtype::Int64
    indices::Ptr{Cvoid}
    index_dtype::Int64
    pointers::Ptr{Cvoid}
    pointer_dtype::Int64
    flags::Int64
    reserved::Int64
    # ABI 15 (MOJOLEARN_SPARSE_COUNTED in flags): the element counts of `pointers`, `indices` and `data`, which the
    # extension knows from its vectors; the core checks them against the shape and nnz (words 13 .. 15)
    pointer_count::Int64
    index_count::Int64
    data_count::Int64
end
struct _SparseHold
    ref::Base.RefValue{_Sparse}
    keep::Any                       # the arrays the descriptor points into
end
_data_ptr(h::_SparseHold) = Ptr{Cvoid}(Base.unsafe_convert(Ptr{_Sparse}, h.ref))
# The matrix `src` describes written by the core into the arrays `dst` describes, in dst's layout, base and dtypes
# (capi/mojolearn_core.h mojolearn_sparse_write). The caller keeps both descriptors' arrays alive.
_sparse_write(src::_Sparse, dst::_Sparse) =
    _check("sparse_write", ccall(_fp_sparse_write[], Int64, (Ref{_Sparse}, Ref{_Sparse}, Int64, Ptr{Int64}),
                                 src, dst, Int64(0), C_NULL))
# without the extension no X is sparse here: a sparse matrix is an AbstractMatrix, laid out once by `_describe`
_sparse_descriptor(X) = nothing
# lane w791: the CSR parts a function answers a sparse output in (data, indices, indptr from 0, shape) as their descriptor
# (`nothing` for any other NamedTuple); the core checks the parts against the shape
function _csr_parts_descriptor(a::NamedTuple)
    all(k -> haskey(a, k), (:data, :indices, :indptr, :shape)) || return nothing
    data, indices, indptr = a.data, a.indices, a.indptr
    (data isa Vector{<:Union{Float32,Float64,Int32,Int64}} && indices isa Vector{<:Union{Int32,Int64}} &&
     indptr isa Vector{<:Union{Int32,Int64}} && length(a.shape) == 2) || return nothing
    d = _Sparse(_SPARSE_CSR, a.shape[1], a.shape[2], length(indices), Ptr{Cvoid}(pointer(data)), _code(eltype(data)),
                Ptr{Cvoid}(pointer(indices)), _code(eltype(indices)), Ptr{Cvoid}(pointer(indptr)),
                _code(eltype(indptr)), _SPARSE_COUNTED, 0, length(indptr), length(indices), length(data))
    return _SparseHold(Ref(d), (data, indices, indptr))
end
# or-ed into a mojolearn_sparse's flags (ABI 14, core-admission row 34): the core makes the matrix dense for a method that
# takes dense X only (its last word the largest element count made dense; 0: the core's 5e7)
const _SPARSE_DENSIFY = Int64(4)

# ---- THE TABLE X (lane forms-c, ABI 15; capi/mojolearn_core.h "A TABLE X", plan TABLE_FORM "julia")
#
# An X whose columns are not all of one number type: a NamedTuple of column vectors (Tables.jl's column table shape;
# `Tables.columntable(df)` gives one from a DataFrame; no dependency is added). It travels as ONE borrowed
# mojolearn_table (6 words) of mojolearn_column pieces (12 words each), passed where x goes with MOJOLEARN_X_TABLE:
#   - a column of numbers (any eltype with a dtype word, Bool, DateTime): one NUMBERS piece, its rank-1 strided
#     descriptor (`_describe`: by pointer, never copied; the core converts once);
#   - a CategoricalArray (the CategoricalArrays extension's `_codes_of`): one CODES piece, its refs by their strided
#     descriptor (unsigned, from 1, 0 missing: MOJOLEARN_COLUMN_ONE_BASED; no code is shifted here) and its levels as
#     one category piece (NUMBERS for number levels, else CELLS); an Arrow.jl DictEncoded column without missing (the
#     Arrow extension's `_codes_of`) likewise, its indices counting from 0;
#   - any other column (strings with `missing`, a Vector{Any}, numbers with `missing`): one CELLS piece, its cells laid
#     out ONCE (`_cells_piece!`): a tag per row, an Int64 word per row, the texts' UTF-8 bytes back to back and rows + 1
#     offsets. `missing` is MOJOLEARN_CELL_NA (the missing category; NaN as a number), `nothing` CELL_NONE.
# Nothing is encoded, sorted, hashed or parsed here: the core keys the categories (GradientBoosting's cat_features) and
# refuses in words what it cannot read. LIFETIME: the table words, the piece blocks, the laid-out cells, the descriptors
# and the caller's columns are held by the `_TableHold` (`keep`), which the call's GC.@preserve keeps alive until the C
# call returns; the core copies what a fitted model keeps (the category map). Cost: a numeric matrix X never reaches
# this code (one `isa NamedTuple` test in `_x_arg`); a table pays one descriptor per number column and one pass over the
# cells of each text column (serial by nature: Julia objects are read one at a time).
struct _TableHold
    words::Vector{Int64}    # the mojolearn_table: rows, cols, n_pieces, pieces, flags, reserved
    keep::Vector{Any}       # the piece blocks, the laid-out cells, the descriptors and the caller's columns
end
_data_ptr(h::_TableHold) = Ptr{Cvoid}(pointer(h.words))

# A CategoricalArray's (refs, levels), or nothing: ext/MojolearnCategoricalArraysExt.jl adds the method (a weak
# dependency); without it no column is categorical here (its CategoricalValues are cells of another kind, refused in
# words by the core). lane caps2-adapt (item 2): ext/MojolearnArrowExt.jl adds an Arrow.jl dictionary-encoded column
# (refs, levels, flags) with its codes counting from 0 (flags 0, the header's default; a third element absent: from 1,
# MOJOLEARN_COLUMN_ONE_BASED). A column of number levels is read as those numbers by every family (the core's rule).
_codes_of(col) = nothing

_word(p::Ptr) = reinterpret(Int64, UInt64(UInt(p)))

# One mojolearn_column (12 words, the header's field order) appended to `block`
function _piece!(block::Vector{Int64}, kind::Int64, feature::Int64, rows::Int64, flags::Int64, data::Ptr, aux::Ptr,
                 text::Ptr, offsets::Ptr, count::Int64)
    push!(block, kind, feature, rows, flags, _word(data), _word(aux), _word(text), _word(offsets), 0, 0, count, 0)
    return block
end

# One NUMBERS piece: the column's rank-1 strided descriptor (`_describe`, by pointer)
function _numbers_piece!(block::Vector{Int64}, keep::Vector{Any}, col::AbstractVector, feature::Int64)
    d = _describe(col, "X column $(feature + 1)")
    push!(keep, d)
    return _piece!(block, _COLUMN_NUMBERS, feature, Int64(length(col)), Int64(0), _data_ptr(d), C_NULL, C_NULL, C_NULL,
                   Int64(0))
end

# One CELLS piece: each cell's exact kind as its tag, its value word (an integer's value, a float's Float64 bits) and
# its text's bytes as the String holds them (no validation, no conversion of the text)
function _cells_piece!(block::Vector{Int64}, keep::Vector{Any}, col::AbstractVector, feature::Int64)
    n = length(col)
    tags = Vector{UInt8}(undef, max(n, 1))
    words = zeros(Int64, max(n, 1))
    offsets = Vector{Int64}(undef, n + 1)
    offsets[1] = 0
    io = IOBuffer()
    r = 0
    for v in col  # (serial by nature: one Julia object per cell)
        r += 1
        tag = _CELL_OTHER
        if v isa AbstractString || v isa Symbol
            write(io, v)
            tag = _CELL_TEXT
        elseif v === missing
            tag = _CELL_NA
        elseif v === nothing
            tag = _CELL_NONE
        elseif v isa Integer
            if typemin(Int64) <= v <= typemax(Int64)
                words[r] = Int64(v)
                tag = _CELL_INTEGER
            elseif v isa Unsigned && v <= typemax(UInt64)
                words[r] = reinterpret(Int64, UInt64(v))    # its own bits: the core rounds it (was Float64 here)
                tag = _CELL_WIDE
            else
                tag = _CELL_OVERFLOW
            end
        elseif v isa Union{Float16,Float32,Float64}
            words[r] = reinterpret(Int64, Float64(v))
            tag = _CELL_REAL
        end
        tags[r] = tag
        offsets[r + 1] = position(io)
    end
    text = take!(io)
    isempty(text) && push!(text, 0x00)  # (a valid address for a column without text)
    push!(keep, tags, words, offsets, text)
    return _piece!(block, _COLUMN_CELLS, feature, Int64(n), Int64(0), pointer(tags), pointer(words), pointer(text),
                   pointer(offsets), Int64(0))
end

# One CODES piece: the refs by their descriptor (`flags`: MOJOLEARN_COLUMN_ONE_BASED for codes from 1, 0 for codes from
# 0), the levels as its one category piece (its own block of 12 words, at `aux`)
function _codes_piece!(block::Vector{Int64}, keep::Vector{Any}, refs::AbstractVector, levels::AbstractVector,
                       feature::Int64, flags::Int64 = _COLUMN_ONE_BASED)
    d = _describe(refs, "X column $(feature + 1) codes")
    cats = Int64[]
    _number_column(levels) ? _numbers_piece!(cats, keep, levels, feature) : _cells_piece!(cats, keep, levels, feature)
    push!(keep, d, cats)
    return _piece!(block, _COLUMN_CODES, feature, Int64(length(refs)), flags, _data_ptr(d), pointer(cats),
                   C_NULL, C_NULL, Int64(1))
end

# A column the core reads as numbers by its descriptor: an eltype with a dtype word (numbers, Bool) or a DateTime
_number_column(col::AbstractVector) = _dword(eltype(col)) >= 0 || eltype(col) <: Dates.DateTime

# The table X as the core takes it: (the hold, rows, cols, MOJOLEARN_X_TABLE). Every column is one piece in X's column
# order; the rows are the first column's length (the core refuses a piece of other rows in words).
function _table_arg(X::NamedTuple, arg::AbstractString = "X")
    cols = Int64(length(X))
    rows = Int64(0)
    block = Int64[]
    keep = Any[X]
    j = Int64(0)
    for col in values(X)  # driver-loop: over the table's columns
        if col isa ArrowColumn
            # lane interchange: the producer's structs, passed through as one ARROW piece (the core reads them)
            j == 0 && (rows = Int64(length(col)))
            push!(keep, col)
            _piece!(block, _COLUMN_ARROW, j, Int64(length(col)), Int64(0), col.array, col.schema, C_NULL, C_NULL,
                    Int64(0))
            j += 1
            continue
        end
        col isa AbstractVector ||
            throw(ArgumentError("$arg: a table's column is a vector; column $(j + 1) is a $(typeof(col))"))
        j == 0 && (rows = Int64(length(col)))
        codes = _codes_of(col)
        if codes !== nothing
            _codes_piece!(block, keep, codes[1], codes[2], j, length(codes) >= 3 ? Int64(codes[3]) : _COLUMN_ONE_BASED)
        elseif _number_column(col)
            _numbers_piece!(block, keep, col, j)
        else
            _cells_piece!(block, keep, col, j)
        end
        j += 1
    end
    isempty(block) && append!(block, zeros(Int64, _COLUMN_WORDS))  # (a valid address for a table of no column)
    push!(keep, block)
    words = Int64[rows, cols, cols, _word(pointer(block)), 0, 0]
    return _Arr(_TableHold(words, keep), rows, cols, _X_TABLE, false, Int64(2))
end

# An array of a call's array block given as a table: a fit's eval_set X (rank 2, rows x cols, MOJOLEARN_X_TABLE); the
# core refuses a table given as any other array in words
function _table_block(a::NamedTuple, key::AbstractString)
    t = _table_arg(a, key)
    return (t.data, Int64(2), Int64[t.rows, t.cols], _X_TABLE)
end

# The X argument of a method: nothing (a method without X, or an optional X not given); a sparse matrix as its descriptor
# (MOJOLEARN_SPARSE_DENSIFY for a method that takes dense X only: the core decides and densifies, ABI 14 row 34); else
# by THE COPY RULE (`_array_arg`) in the dtypes the method reads: X in its own dtype ("given", a DateTime X described as
# nanoseconds), complex64 ("C64": any other complex described, the core casts once), else the four core reals; a rank-3
# X (samples x steps x features) is ONE rank-3 strided descriptor (the core reads its steps: ABI 15, lane
# adapters-thin K7 row 22: the fit's and the call's flags carry no step field; lane behind-c-b, E2: nor the form ask's,
# mojolearn_member_call_form reads the descriptor). (Deleted: the rank refusals, `_x3_arg`'s permuting copy,
# `_given_x_arg`'s copies, `_steps_word`.)
function _x_arg(X, s)
    X === nothing && return _NO_ARR
    # lane forms-c: THE TABLE X (a NamedTuple of columns), sent for every method; the core refuses it in its words for a
    # method that takes X as an array (core12 SchemaMethod.x_table; lane del-g2 deleted the `s.x_table` test here)
    X isa NamedTuple && return _table_arg(X)
    hold = _sparse_descriptor(X)
    if hold !== nothing
        d = hold.ref[]
        if !_has(s.inputs, _INPUT.sparse)
            hold.ref[] = _Sparse(d.layout, d.rows, d.cols, d.nnz, d.data, d.data_dtype, d.indices, d.index_dtype,
                                 d.pointers, d.pointer_dtype, d.flags | _SPARSE_DENSIFY, Int64(0), d.pointer_count,
                                 d.index_count, d.data_count)
        end
        return _Arr(hold, d.rows, d.cols, _LAYOUT_SPARSE, false, Int64(2))
    end
    # (lane last-g2: X described in every dtype and rank; the core reads the method's dtypes ("given", C64, the core reals)
    # and ranks from its schema. Deleted: the accepted dtypes and ranks chosen here by `s.x_dtype`)
    return _array_arg(X, "X")
end

# ABI 15 (lane adapters-thin, K7 leftover copy=False): the caller's own float32 X, by pointer, row-major (a dense Vector,
# a row-major PermutedDimsArray) and writable, given to a TRANSFORM / INVERSE_TRANSFORM, is marked
# MOJOLEARN_ARRAY_INOUT; the core alone decides whether to write it (a scaler's copy=False). One compare per call.
# For a Julia user against ff270fa293 (thin2-g2, kept): StandardScaler / MinMaxScaler transform / inverse_transform with
# copy=false (the constructor's or the call's) now ALSO write the result into such an X (a Float32 Vector, an n x 1 or
# 1 x n Matrix, a row-major PermutedDimsArray of a Float32 Array); before, X was never written and copy=false was
# silently ignored for the caller's X. scikit-learn's copy=False is "do inplace scaling" where the input allows, so this
# is the fix. A column-major Float32 Matrix (rows, cols > 1), any other dtype, or copy=true: unchanged (not written).
# Lane last-g2 (py-thin's `_call` rule): X is always described, so the mark is "the caller's own memory, described,
# not laid out here"; the core alone decides whether to write it (a float32 X it admits by pointer, C-dense; a column-major
# or converted X is never written: core/member_host_door.mojo `_write_back`, capi `_call_named_body`). (Deleted: the
# float32 / Array / PermutedDimsArray tests here, a dtype and layout decision.)
_inout(xa::_Arr, op::Int64) =
    (op == _OP_TRANSFORM || op == _OP_INVERSE_TRANSFORM) && xa.dtype == _LAYOUT_STRIDED && !xa.copied ?
    _Arr(xa.data, xa.rows, xa.cols, xa.dtype | _ARRAY_INOUT, false, xa.rank) : xa


# ---- y AS THE CALLER HOLDS IT (ABI 14, lane adapters2; core-labels-out rows 4-7: capi/mojolearn_core.h
# "THE LABELS RULE"): no adapter encodes, maps, routes or types labels. A fit passes its y as held (lane behind-c-b, E1:
# through mojolearn_member_call_named, which takes it as given) and the core routes it by the method's schema (labels encoded, targets cast, a
# y taken as given kept; a method of class codes without labels refused in Python's words); a SCORE / TRANSFORM y the
# same way.
#   - NUMBERS: any real vector by THE COPY RULE (a dense Float32 / Float64 / Int32 / Int64 Vector by pointer, any other
#     described); a matrix y (one column per target) is DESCRIBED (rank 2 says it is a matrix).
#   - TEXT: strings, Symbols or Chars (any AbstractString, Symbol or AbstractChar element) are copied ONCE into one
#     buffer of NUL-ended UTF-8 values (y_dtype MOJOLEARN_DTYPE_TEXT, rows x 1; `_text_labels_arg`): the C library's one
#     form for text, described with its byte count (the core refuses a label holding a NUL character). predict on text labels answers the LABELS themselves (mojolearn_member_call_form's
#     MOJOLEARN_CALL_FORM_RESULT). (Deleted: `_label_map`, `_target_arg`, `_fit_y`'s routing and its NotImplementedError.)

const _TextLabel = Union{AbstractString,Symbol,AbstractChar}

# capi/mojolearn_core.h MOJOLEARN_TEXT_NA (the missing label) and MOJOLEARN_TEXT_MIXED (a value that is no text among
# text labels, its type's name after it): single bytes that are never a byte of valid UTF-8
const _TEXT_NA = 0xff
const _TEXT_MIXED = 0xfe

# THE TEXT LABELS TEST, one for a y and a function's label array (adapters-a-owed: was one rule in `_y_arg` and another
# in `_function_array`): a vector of a text eltype, or of a wider eltype (not numbers, not DateTimes) that holds a text
# label: its other values travel as the core's words (`_text_labels_arg`), refused by the core in np.unique's words.
# One scan, only for a vector of a wider eltype; a Vector{String} or a real vector pays one eltype test.
_is_text_labels(a) = a isa AbstractVector && (eltype(a) <: _TextLabel ||
                                              (!(eltype(a) <: Union{Number,Dates.DateTime}) &&
                                               any(e -> e isa _TextLabel, a)))

# A MATRIX of text labels (those of several outputs, one column each; a recurrent classifier's one label a step, n x T),
# of a text eltype or a wider one that holds a text label, as a vector's: its values go in Julia's column-major order,
# said so with its extents, as a numeric matrix's do; the core reads it by its layout.
_is_text_matrix(a) = a isa AbstractMatrix && (eltype(a) <: _TextLabel ||
                                              (!(eltype(a) <: Union{Number,Dates.DateTime}) &&
                                               any(e -> e isa _TextLabel, a)))

function _y_arg(y)
    y === nothing && return _NO_ARR
    (_is_text_labels(y) || _is_text_matrix(y)) && return _text_labels_arg(y)
    return _array_arg(y, "y")
end

# The packed TEXT buffer of `labels` (the one copy the C library's text form needs: each value's UTF-8 bytes and a
# NUL, one after the other). Once per fit, score or restore; `write` copies a String's / Symbol's bytes as they are.
# Lane thin8-g2 (core9 item 9, capi/mojolearn_core.h MOJOLEARN_TEXT_NA): a `missing` / `nothing` label among text labels
# is the one byte 0xFF, the missing label. adapters-a-owed (MOJOLEARN_TEXT_MIXED): any other value that is no text label
# (a number among strings) is the byte 0xFE and its type's name; the core refuses either in np.unique's words where it
# takes labels (was: this adapter's own ArgumentError for a value of another type).
# Lane w712: the buffer is DESCRIBED with its byte count (capi/mojolearn_core.h "DESCRIBED TEXTS"), so the core refuses a
# label holding a NUL character, in one set of words (deleted: the count of the buffer's NULs and this adapter's
# ArgumentError). A matrix's values go in Julia's own column-major order, its descriptor's extents its own.
function _text_labels_arg(labels::AbstractArray)
    io = IOBuffer(; sizehint = 8 * length(labels))
    for v in labels
        if v === missing || v === nothing
            write(io, _TEXT_NA)
        elseif v isa _TextLabel
            write(io, v)
        else
            write(io, _TEXT_MIXED)
            write(io, string(nameof(typeof(v))))
        end
        write(io, 0x00)
    end
    buf = take!(io)
    w = zeros(Int64, _STRIDED_WORDS)
    w[1] = reinterpret(Int64, UInt64(UInt(_data_ptr(buf))))
    w[2], w[3], w[6] = _DTYPE_TEXT, Int64(ndims(labels)), Int64(length(buf))
    for k in 1:ndims(labels)
        w[6 + k] = Int64(size(labels, k))
    end
    return _Arr(_Desc(w, buf), Int64(size(labels, 1)), Int64(size(labels, 2)),
                _LAYOUT_STRIDED | _DTYPE_TEXT | (ndims(labels) == 2 ? _LAYOUT_COLUMN_MAJOR : Int64(0)), true,
                Int64(ndims(labels)))
end

# (lane behind-c-b, E2: `_y_word`, the y word of the sizing ask, deleted: mojolearn_member_call_form takes y as the call
# passes it and reads its element word and rank from it)

# ---- the method slots (generated, one per offered method; their words read once when the package loads)

mutable struct _Method
    estimator::String
    name::String
    shape::Symbol                   # its rows output's column rule: :one, :d (X's), :t (y's), :k (the core's), :none
    op::Int64
    fit_output::Int64
    inputs::Int64
    output::Int64
    output_dtype::Int64
    role::Int64
    query::Int64
    refused::Union{Nothing,MojolearnError}  # the core's refusal when it did not describe the method
    # lane W2-GEN (generated from the manifest, offer.call_form): :result (every output kept in a RESULT, n_dst 0),
    # :names (op NAMES: the RESULT's TEXT field "names"), :core (the form the core's method answer gives), :self (the
    # model from an operation that is not a fit, thin6-g2b)
    call::Symbol
    # (lane thin8-g2: `outputs`, the order a RESULT's fields were sorted into, is deleted: the core keeps that order)
    position_params::Vector{String} # the keywords that are positions: the test runners' list (the core shifts them
                                    # by the state's base, lane last-g2; thin6-g2: `positions` deleted)
    result_object::Vector{String}   # Python's result object: these attributes are read and returned after the call
    # (lane adapters-thin K6: `nested` deleted: a "nested_result" RESULT arrives with dotted names, nested by
    # `_result_value`)
    # (lane last-g2: `x_dtype`, the dtypes `_x_arg` chose X's pointer by, deleted: X is always described)
    # lane wire-gen (ABI 13): a method of the RICH form (`_call_rich`: C54 array block, C55 outputs, C59 admit), or
    # nothing (every other method keeps its form)
    rich::Any
    # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a sparse X is answered sparse (`_sparse_answer`)
    sparse_out::Bool
    # lane wire-gen2 (lack-a2 W10): a fit's keyword arrays (eval_set, group_id, ...): the rich form used when one of
    # `array_kw` is given (`_fit!`), every other fit keeps its path
    rich_kw::Any
    array_kw::Vector{String}
    # lane adopt-jl-lean (core-forms B3; the manifest's "grid_candidates"): the call answers grid candidates AS VALUES,
    # read as Python's dicts (`_candidates`)
    grid::Bool
    # (lane del-g2, core12: `x_table` deleted: the core refuses a table X for a method that takes an array)
    # (lane behind-c-b, E2: `xform`, the manifest's "the method states an x form" that chose output_form_x here, deleted:
    # mojolearn_member_call_form answers every call's form in X's terms, words 9 .. 17)
end
_Method(estimator, name, shape; call::Symbol = :core,
        position_params = String[], result_object = String[],
        rich = nothing, sparse_out::Bool = false, rich_kw = nothing, array_kw = String[], grid::Bool = false) =
    _Method(estimator, name, shape, 0, 0, 0, 0, -1, 0, -1, _NOT_LOADED, call,
            String[p for p in position_params],
            String[a for a in result_object], rich, sparse_out, rich_kw, String[a for a in array_kw], grid)

# lane wire-gen2 (C60 "output" "same" / "csr"): a sparse X's answer from the RESULT's fields (data; indices / indptr /
# shape when the core gives them, 0-based CSR of the logical matrix; absent: X's own structure). The SparseArrays
# extension gives it its form; without it no X is sparse, so the fields are returned as they are.
_sparse_answer(X, fields) = fields

# A METHOD'S answer that the model's settings make a CSR matrix (sparse_output = true, a ColumnTransformer's
# sparse_threshold, a SparseRandomProjection of a sparse X): the NamedTuple (data, indices, indptr, shape), its shape
# included; with SparseArrays loaded the extension's more specific method answers a SparseMatrixCSC. Every other RESULT
# is the nested reader's value. (The container attributes keep the Vector of three arrays, `_csr_items`.)
_csr_answer(::Any, fields) = fields

function _method_value(r::Int64)
    rd = _result_read(r)
    return rd.form[1] == _RESULT_FORM_CSR ? _csr_answer(Val(:csr), _result_tree(rd)) : _result_value(rd)
end

# The fields of a sparse X's answer (`_sparse_answer` gives them X's form): a CSR RESULT's four parts by name.
function _sparse_fields(r::Int64)
    rd = _result_read(r)
    return rd.form[1] == _RESULT_FORM_CSR ? _result_tree(rd) : _result_value(rd)
end

# lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): the manifest's view of a rich method. `order` its Python
# positions (an admit method's arrays then its values not keyword-only; any other method its inputs then Python's
# positional keywords), `arrays` (name, dtypes, optional, variadic), `outputs` (name, kind, class of a state, text
# form, conditional), `x_dtype` (:U8 / :I64 / :core), `ragged` (X items laid out back to back, their lengths as y),
# `aliases` (an input's Python name => its schema name).
struct _Rich
    order::Vector{String}
    arrays::Vector{Tuple{String,Bool,Bool,Bool}}  # name, writable, optional, variadic
    arrays_named::Bool
    outputs::Vector{Tuple{String,Symbol,String,Bool}}  # (name, kind, class, when; thin3-g2: no text form, the core's)
    x_dtype::Symbol
    ragged::Bool
    aliases::Dict{String,String}
    # lane adapt2 (nn2b2 W1): the arrays that are the model's held arrays (`m.held`), no argument of the caller's
    held::Vector{String}
    # adapters4 (genfix4 G4-2): array => the estimator param whose model's held arrays it is (GradScaler.step's
    # params: the optimizer's own), no argument of the caller's
    held_by::Dict{String,String}
    # adapters4 (difference 2): Python's positional slots of names the C form leaves out ("unused"): a value given
    # there is dropped (Python's `name=None` passes nothing), so the later slots stay Python's
    unused::Vector{String}
    # lane w667 (task O, the manifest's "holds"): the arrays the call ADDS to the model's held arrays (an optimizer's
    # add_param_group): the caller's own, kept in `m.held` after the call, so every later "held" block passes them
    holds::Vector{String}
end
_Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases) =
    _Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, String[], Dict{String,String}(), String[],
          String[])
_Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, held) =
    _Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, held, Dict{String,String}(), String[],
          String[])
_Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, held, held_by) =
    _Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, held, held_by, String[], String[])
_Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, held, held_by, unused) =
    _Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, held, held_by, unused, String[])

# One array of a C54 block as the core takes it: `_function_array` (ABI 13 / 14: an array the method declares float32
# only is cast once by the core when given in another dtype or layout; nothing is narrowed here).
# lane forms-c: a table (a NamedTuple of columns) as MOJOLEARN_X_TABLE (`_table_block`: a fit's eval_set X; the core
# refuses it in words as any other array)
_rich_array(a, key::String) = a isa NamedTuple ? _table_block(a, key) : _function_array(a, key)

# The core writes the caller's Float32 storage: row-major storage straight by pointer (below), any other layout through
# its copy written back after the call (audit w682d: the line said row-major only).
function _writable_array(a, key::String)
    if a isa Vector{Float32}
        return (a, Int64(1), Int64[length(a)], _DTYPE_F32 | _ARRAY_INOUT)
    elseif a isa PermutedDimsArray{Float32} && parent(a) isa Array && ndims(a) <= _RANK_MAX &&
           typeof(a).parameters[3] == Tuple(ndims(a):-1:1)
        return (parent(a), Int64(ndims(a)), Int64[size(a)...], _DTYPE_F32 | _ARRAY_INOUT)
    end
    # any other array goes as Julia holds it (its own dtype and layout, described): the CORE writes a Float32 one of
    # any layout (a column-major Matrix or Array of any rank, a strided view: its copy written back after the call,
    # lane w682c) and refuses another dtype in its words ("is written in place, so it must be float32"), as for every
    # language. (Deleted: this adapter's own refusal, "must provide writable row-major Float32 storage".)
    return _rich_array(a, key)
end

# THE RICH CALL of `s` on `m` (mojolearn_member_call_named with the array block and the dst block): `args` the Julia
# call's positional arguments (Python's positions in order; more go to a *args array list), `kwargs` the keywords.
# Returns one output as itself, several as a NamedTuple in Python's order, the model for "self", nothing for "none".
function _call_rich(@nospecialize(m::Estimator),s::_Method, args::Tuple, kwargs, r::_Rich = s.rich::_Rich)
    _usable(s)
    h = _live(m)
    given = Dict{String,Any}(get(r.aliases, String(k), String(k)) => v for (k, v) in pairs(kwargs) if !(v isa _Unset))
    slots = [n for n in r.order if !haskey(given, n)]
    k = min(length(args), length(slots))
    for i in 1:k
        given[slots[i]] = args[i]
    end
    extra = collect(Any, args[k+1:end])
    if !isempty(extra) && !any(a -> a[4], r.arrays)
        throw(ArgumentError("$(s.name) takes $(length(r.order)) positional arguments ($(length(args)) given)"))
    end
    for n in r.unused
        delete!(given, n)  # (adapters4, difference 2: an unused slot's value is dropped, as Python passes nothing)
    end
    # (wave 17, julia.log of box job cpc1-0092: an X the method DECLARES among its arrays (Sequential.train_step /
    # train_steps / evaluate / loss_and_grads, SplitConformalRegressor.predict_interval, Tree/KernelExplainer.shap_values,
    # SCVI.get_latent_representation / get_elbo, Conv2d / BatchNorm2d.transform: 52 methods, none ragged) is the array
    # block's entry "X" in its declared place, as Python's `_block_arrays` and the C runner send it; it was popped here
    # as the call's X and the core answered "missing 1 required positional argument: 'X'". A ragged X keeps its items.)
    x_in_block = !r.ragged && any(a -> a[1] == "X", r.arrays)
    X = x_in_block ? nothing : pop!(given, "X", nothing)
    # (lane mlb-fix: y is taken as the call's y below, AFTER the declared arrays: a method whose array is named "y" (THE
    # LABEL SETS, MultiLabelBinarizer: its samples' label sets, one block entry "y" each) has its value in the block.
    # Was: popped here first, so the sets went as one y and the block was empty)
    w = pop!(given, "sample_weight", nothing)
    xa, ya = _NO_ARR, _NO_ARR
    # thin4-g2 (thin3-core row 31, core/member_call_forms.mojo member_call_ragged): a RAGGED X is the array block's
    # entries named "X", one vector per item (bytes, a text's UTF-8 bytes, or int64 ids), no y; the core joins them once.
    # (Deleted: the items' join here and their lengths sent as y. Lane thin8-g2, capi-root2 g2 #1: an id item goes as
    # the caller holds it, by THE COPY RULE; the core casts float64 / int32 ids to int64 once in its parallel join and
    # refuses a non-whole id in words. Deleted: the Vector{Int64} copy of every item.)
    # (wave 17, box job cpc1-0092: an X of NUMBERS given to a ragged method is the JOINED form, the C caller's: the items'
    # bytes or ids back to back, the lengths as y (encode_batch, BpeVocabularyTrainer.train, decode_batch); it goes as the
    # call's X below and the core cuts it by y. It was taken as items, one per element: String(::UInt8) / an id per
    # item and the core's "give no y". Items are a vector of texts or of vectors.)
    ragged = r.ragged && X !== nothing && !(X isa AbstractArray{<:Number}) ?
             (r.x_dtype === :U8 ? Any[e isa Vector{UInt8} ? e : e isa AbstractVector{UInt8} ? Vector{UInt8}(e) :
                                      Vector{UInt8}(codeunits(String(e))) for e in X] :
                                  Any[e for e in X]) : nothing
    if ragged !== nothing
        # (the items go in the array block below)
    elseif r.x_dtype === :U8 && X !== nothing
        # (wave 5, julia.log p3lm1 encode 'String(::Matrix{UInt8})': a byte text held as a one-row or one-column UInt8
        # matrix, the C form (1, n), is its bytes in order; any other matrix is no text and String refuses it)
        # (lane w712: a caller's own bytes described as they are held; deleted: the copy of them. A text's bytes are
        # read out of the String once, an empty X its one row of none)
        X isa AbstractMatrix{UInt8} && min(size(X)...) <= 1 && (X = vec(X))
        if X isa AbstractVector{UInt8} && !isempty(X)
            xa = _array_arg(X, "X")
        else
            bytes = X isa AbstractVector{UInt8} ? UInt8[] : Vector{UInt8}(codeunits(String(X)))
            xa = _Arr(bytes, Int64(1), Int64(length(bytes)), _DTYPE_U8, true)
        end
    elseif r.x_dtype === :I64 && X !== nothing
        # (lane thin9-g2, core10 item 4: ids as the caller holds them; lane w712: any vector or matrix of them DESCRIBED,
        # as every array is: the core reads a matrix's ids in row-major order, casts them to int64 once and refuses a
        # non-whole id in words. Deleted: the permuted copy of a matrix and the Vector{Int64} copy of every other form)
        xa = isempty(X) ? _Arr(Int64[], Int64(1), Int64(0), _DTYPE_I64, true) : _array_arg(X, "X")
    end
    # (audit r8-jrlo: a plain X and the weights are described after the plain-fit branch below, so a fit that takes
    # that branch describes them once, in `_fit!`; was: here, and again in `_fit!`)
    # the array block: the declared arrays in order (an absent optional one is not given), a variadic list last; an
    # "arrays_named" Dict / NamedTuple keeps the caller's names
    akeys, adata, aranks, ashapes, adtypes = String[], Any[], Int64[], Vector{Int64}[], Int64[]
    function push_array!(key::String, a, describe::F) where {F}
        data, rank, shape, dtype = describe(a, key)
        push!(akeys, key); push!(adata, data); push!(aranks, rank); push!(ashapes, shape); push!(adtypes, dtype)
    end
    if ragged !== nothing
        for item in ragged  # (one block entry per item: the caller's own vector where it is one)
            push_array!("X", item, _rich_array)
        end
    end
    held_more = Any[]  # lane w667: the arrays of the method's "holds" list (none for every other method)
    for (name, writable, optional, variadic) in r.arrays
        describe = writable ? _writable_array : _rich_array
        if name in r.held
            # lane adapt2 (nn2b2 W1): the construction's held arrays, in the declared place
            for item in getfield(m, :held)
                push_array!(name, item, describe)
            end
            continue
        end
        if haskey(r.held_by, name)
            # adapters4 (genfix4 G4-2): the held arrays of the model given as that param (it is still sent as its
            # estimator handle); a value that keeps none passes none (the core refuses the call in its words)
            owner = get(given, r.held_by[name], nothing)
            if owner isa Estimator
                for item in getfield(owner, :held)
                    push_array!(name, item, describe)
                end
            end
            continue
        end
        a = pop!(given, name, nothing)
        if variadic && r.arrays_named && (a isa AbstractDict || a isa NamedTuple)
            # audit fix-cpp-args (2026-12-10): a named block's list given as a Dict / NamedTuple (the conformal
            # fit_params_arrays = Dict("sample_weight" => w)) goes under the caller's keys, as R's and C++'s do; it went
            # through `collect` as Pairs under the list's own name, and the core found no entry by the caller's key
            for (key, item) in pairs(a)
                push_array!(String(key), item, describe)
            end
            for item in extra
                push_array!(name, item, describe)
            end
        elseif variadic
            # (wave 2, box job cpc1-0080: one array of numbers given for the list, DistributedProgram.fit's arrays = X,
            # is ONE item; `collect(Any, a)` took its elements and vcat with `extra` was a DimensionMismatch "number of
            # columns of each array must match": load_control, distributed_part member cases)
            items = a === nothing ? extra :
                    a isa AbstractArray && !(a isa AbstractVector && !(eltype(a) <: Number)) ?
                    Any[a, extra...] : Any[collect(Any, a)..., extra...]
            for item in items
                push_array!(name, item, describe)
            end
            if name in r.holds
                append!(held_more, items)  # lane w667: kept with the held arrays once the call succeeded
            end
        elseif a !== nothing
            if r.arrays_named && (a isa AbstractDict || a isa NamedTuple)
                for (key, item) in pairs(a)
                    push_array!(String(key), item, describe)
                end
            elseif a isa Tuple || (a isa AbstractVector && !isempty(a) &&
                                   (all(e -> e isa Tuple, a) || all(e -> e isa AbstractArray, a)))
                # lane wire-gen2 (lack-a2 W10): a tuple keyword (eval_set = (X_val, y_val)) or a vector of them: each
                # array under the repeated key, in order. (Wave 17: a vector of arrays, eval_set = [X_val, y_val], the
                # same entries; it went whole to `_function_array`, and the core counts the entries in its words)
                for item in (a isa Tuple || !all(e -> e isa Tuple, a) ? a : Iterators.flatten(a))
                    push_array!(name, item, describe)
                end
            else
                push_array!(name, a, describe)
            end
        elseif !optional && (name != "X" || x_in_block) && name != "sample_weight"
            # lane fix-julia-r audit (fix-cpp-args finding, as C++ / Rust / Go): a REQUIRED declared array not given
            # keeps its slot as the one None form (no data, rank 0): the core reads some blocks by POSITION (conformal
            # X_train, y_train, X_conformalize, y_conformalize), so leaving it out put the next array in its slot, read
            # as the wrong argument; a None slot is the core's "missing required argument" in its words. ("X" and
            # "sample_weight" go as the call's X and weights, never in the block; an absent OPTIONAL one is still not
            # given)
            push!(akeys, name); push!(adata, nothing); push!(aranks, 0); push!(ashapes, Int64[])
            push!(adtypes, _DTYPE_F64)
        end
    end
    # the call's y: what the declared arrays left (lane mlb-fix: moved here from before the block)
    y = pop!(given, "y", nothing)
    if ragged === nothing && X !== nothing && r.x_dtype !== :U8 && r.x_dtype !== :I64
        xa = _x_arg(X, s)
    end
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    if y !== nothing
        ya = _y_arg(y)
    end
    kw = _keywords(given)
    nout = length(r.outputs)
    words = zeros(Int64, 2 * max(nout, 1))
    dsts = Ptr{Cvoid}[C_NULL for _ in 1:nout]
    dranks = zeros(Int64, nout)
    dtypes = fill(_DTYPE_I64, nout)
    two = Int64[2]
    want = false
    any_dst = false
    # (wave 23, box job cpc1-0095: a FIT of the rich form with a fit output, AgglomerativeClustering.fit_predict with its
    # connectivity block, asks its output as `_fit!` does, op FIT with the fit output in the flags' query field; it went
    # with flags 0, a plain fit, and its RESULT held no labels: "the call answers no output", 2 member cases)
    flags = (s.op == _OP_FIT || s.op == _OP_PARTIAL_FIT) && s.fit_output != 0 ? s.fit_output :
            s.query >= 0 ? s.query + 1 : Int64(0)
    value = Ref{Float64}(0.0)
    # THE ONE MEMBER CALL (`_member_call`; audit of lane behind-c-b, the collapse: this form's own ccall, its RESULT read
    # and free are deleted): the array block, one dst per tensor / int / state output (the words below), the RESULT read
    # by name (lane adapters-thin, K1: each output by its name, nested by "@nesting": a list output's items)
    got, notes, noticed = _serially(m) do
        GC.@preserve words two begin
            for (i, o) in enumerate(r.outputs)
                kind = o[2]
                if kind === :tensor || kind === :int || kind === :state
                    dsts[i] = Ptr{Cvoid}(pointer(words, 2 * i - 1))
                    dranks[i] = kind === :state ? 1 : 0
                    any_dst = true
                end
                # (an output that exists for some calls only, o[4]: the RESULT is asked so the core's "@present" can
                # say whether this call has it)
                want |= kind in (:tensors, :data, :array) || o[4]
            end
            shapes = Ptr{Int64}[kind === :state ? pointer(two) : Ptr{Int64}(C_NULL) for (_, kind) in r.outputs]
            _member_call(m, h, s.op, flags, xa, ya, wa, kw, (akeys, adata, aranks, ashapes, adtypes),
                         any_dst ? Int64(nout) : Int64(0), dsts, dranks, shapes, dtypes, value, want, _rich_read)
        end
    end
    fields = got === nothing ? Dict{String,Any}() : got[1]
    # the outputs the core marked absent for this call (the RESULT's "@present", one byte per output in the method's
    # output order; nothing: every output exists): read as absent, decided by the core, never by the manifest
    present = got === nothing ? nothing : got[2]
    notes === nothing || isempty(notes) || _emit_notices(notes)
    noticed && _warn_notices(m)
    # lane w667: the arrays a method added (add_param_group) held from here on, after the others (a refusal threw above)
    isempty(held_more) || append!(getfield(m, :held), held_more)
    names, vals = Symbol[], Any[]
    for (i, (name, kind, cls, _)) in enumerate(r.outputs)
        kind in (:self, :none) && continue
        present !== nothing && i <= length(present) && present[i] == 0 && continue  # absent in this call (the core's)
        val = if kind === :tensor
            words[2i-1] == 0 ? nothing : MojolearnTensor(m, words[2i-1])
        elseif kind === :int
            words[2i-1]
        elseif kind === :state
            # (lane adapt2, lm3c (2): a state the manifest names no one class of (a block of one of several kinds,
            # another family's): the class the core answers for it, mojolearn_estimator_class)
            words[2i] == 0 ? nothing : _model(Estimator{Symbol(isempty(cls) ? _state_class_name(words[2i]) : cls)},
                                              words[2i], words[2i-1], Pair{Symbol,Any}[])
        elseif kind === :tensors
            # (lane w1215a: a rank-0 field is ONE tensor: Session.scan's final_state for one init_state; `vec` has no
            # method of a number)
            ids = get(fields, name, nothing)
            ids === nothing ? nothing : ids isa Integer ? MojolearnTensor(m, Int64(ids)) :
                MojolearnTensor[MojolearnTensor(m, Int64(id)) for id in vec(ids)]
        elseif kind === :scalar
            value[]
        else
            # (a text output is the core's TEXT / BOOL answer already: thin2-core row 32)
            # (wave 17, julia.log fam2d agglomerative: a FIT whose output is a rows output, fit_predict's labels, is the
            # RESULT's one public field under the core's name, not the method's: the method's one output is that
            # field, as the C runner reads "its one" output; read only when the name finds none)
            v = get(fields, name, nothing)
            v === nothing && length(fields) == 1 && length(r.outputs) == 1 ? first(values(fields)) : v
        end
        push!(names, Symbol(name))
        push!(vals, val)
    end
    isempty(vals) && return any(o -> o[2] === :self, r.outputs) ? m : nothing
    length(vals) == 1 && count(o -> !(o[2] in (:self, :none)), r.outputs) == 1 && return vals[1]
    return NamedTuple{Tuple(names)}(Tuple(vals))
end

function _resolve!(s::_Method)
    op, fo, inputs, output, od, role, query = (Ref{Int64}(0) for _ in 1:7)
    rc = ccall(_fp_estimator_method[], Int64,
               (Cstring, Cstring, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64},
                Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               s.estimator, s.name, 0, C_NULL, 0, C_NULL, op, fo, inputs, output, od, role, query)
    if rc != 0
        s.refused = _core_error("estimator_method", rc)
        return s
    end
    s.op, s.fit_output, s.inputs, s.output = op[], fo[], inputs[], output[]
    s.output_dtype, s.role, s.query = od[], role[], query[]
    s.refused = nothing
    return s
end

@inline _usable(s) = s.refused === nothing || throw(s.refused)
@inline _has(mask::Int64, bit::Integer) = (mask & bit) != 0

# THE PRESENTED FORM of the coming call (lane behind-c-b, E2: mojolearn_member_call_form, asked with THE CALL'S OWN
# ARGUMENTS: op, flags, X, y and the keyword count exactly as `_call!` passes them): form[1 .. 8] = rows, cols, dtype (a
# class-coded output of a fit on numeric labels: the fit's y dtype; on TEXT labels MOJOLEARN_DTYPE_TEXT), rank (1 .. 3),
# extents, call form (MOJOLEARN_CALL_FORM_RESULT: no dst, the output is the RESULT field of the call; a call given
# keywords that size its answer is answered so by the core), and form[9 .. 17] the answer's rank and extents in X's terms.
# A fit output's ask is op FIT with the output in the flags' query field. Called under the state's lock. (Deleted, lane
# behind-c-b: `_output_form` / `_output_form_x` and the choice between them by the manifest's `xform`, `_steps_word`,
# `_y_word`, the X-less rows rule, the targets word and MOJOLEARN_SIZE_FIT_OUTPUT: every one the core's now. Earlier:
# `_out_type`, `_out_vector`, `_ask_outputs`, the label dtype and y form the runtime kept, `_label_map`.)
function _call_form(@nospecialize(m::Estimator),h::Int64, op::Int64, flags::Int64, xa::_Arr, ya::_Arr, kw::_Named)
    form = zeros(Int64, _X_FORM_WORDS)
    xd, yd = xa.data, ya.data
    rc = GC.@preserve xd yd ccall(_fp_member_call_form[], Int64,
                                  (Int64, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64,
                                   Int64, Int64, Ptr{Int64}),
                                  m.family, h, op, flags, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows,
                                  ya.cols, ya.dtype, Int64(length(kw.keys)), form)
    _check("member_call_form", rc)
    return form
end

# The Julia array the core writes for a presented form (`out`, the dst's dtype word): rank 1 a Vector, rank 2 a Matrix
# (column-major: MOJOLEARN_LAYOUT_COLUMN_MAJOR for the four core reals; another dtype is written row-major and viewed
# in Julia's order), rank 3 row-major memory viewed as an (n, t, f) array without a copy. Layout only.
function _form_array(form::Vector{Int64})
    rows, cols, code, rank = form[1], form[2], form[3], form[4]
    T = _io_type(code)
    if rank <= 1
        return Vector{T}(undef, rows), code
    elseif rank == 2
        code in _CORE_CODES && return Matrix{T}(undef, rows, cols), code | _LAYOUT_COLUMN_MAJOR
        return PermutedDimsArray(Matrix{T}(undef, cols, rows), (2, 1)), code
    end
    return PermutedDimsArray(Array{T}(undef, form[7], form[6], form[5]), (3, 2, 1)), code
end

# The dst of a form given X and how the answer is presented: the member's own form (`_form_array`) where the answer's
# rank and extents are that form's; else rows x cols in C order (one buffer, viewed as written) and the answer that
# buffer at the core's rank and extents without a copy: rank 0 its one value, rank 1 the buffer, rank r a row-major
# view (as `_form_array`'s rank 3). (Deleted with it: any reshape of X or of an answer in this runtime; the core
# decides the rank.) Layout only.
function _form_x_array(form::Vector{Int64})
    rank = Int(form[9])
    # The member can present a matrix as one vector (one code per time step).
    # A direct destination must fit the native rows and columns as well as the public shape.
    if form[4] == rank && form[1] == form[5] == form[10]
        cols = max(form[2], 1)
        if (rank == 1 && cols == 1) ||
           (rank == 2 && cols == form[6] == form[11]) ||
           (rank == 3 && form[6] == form[11] && form[7] == form[12] && cols == form[6] * form[7])
            return (_form_array(form)..., nothing)
        end
    end
    ext = @view form[10:9 + rank]
    T = _io_type(form[3])
    buf = Vector{T}(undef, form[1] * max(form[2], 1))
    return PermutedDimsArray(reshape(buf, max(form[2], 1), form[1]), (2, 1)), form[3], (buf, ext)
end

function _x_answer(dst, held)
    held === nothing && return dst
    buf, ext = held
    r = length(ext)
    r == 0 && return buf[1]
    r == 1 && return buf
    return PermutedDimsArray(reshape(buf, reverse(Tuple(ext))...), Tuple(r:-1:1))
end

# THE FORMED CALL (audit of lane behind-c-b, the collapse: was written twice, in `_fit!` for a fit output and in
# `_apply` for a call): the form of the coming call asked with its own arguments (`_call_form`), then the one call into
# the array of that form in the shape the core reports (`_form_x_array`: the member's own form where X's terms agree
# with it, words 9 .. 17 otherwise), or, for a RESULT or LIST form (TEXT labels, a call whose keywords size its answer,
# a fit of several outputs), the RESULT call read by the one nested reader. Two C calls, as each copy made. `fit`: a
# fit's warnings and weights (a call's RESULT form takes none: SCORE never comes here). Under the state's lock.
#
# Lane predict-cache (Andrew 2026-12-11): a PLAIN call (`_plain_call`, no y, X a described array) takes its form from
# the model's kept forms (`_kept_form`) while `_FORM_GENERATION` is the one it was asked at: ONE C call, made with
# MOJOLEARN_CALL_CHECK_DST (the core sizes the answer inside the call and refuses a dst of other extents before anything
# is written, src/capi/mojolearn_core_capi.mojo `_dst_extents_refuse`). A refused call made from a kept form drops the
# model's kept forms and asks the form again: a different answer is called once more with it; the same answer (or a
# refused ask) raises the call's own refusal. Any other call asks every time, as before.
function _formed_call(@nospecialize(m), h,op::Int64, flags::Int64, xa, ya, wa, kw::_Named; fit::Bool = false)
    keyed = m isa Estimator && !fit && isempty(kw.keys) && ya.data === nothing && _plain_call(op, flags) && xa.data isa _Desc &&
            (xa.dtype & ~_ARRAY_INOUT) == _LAYOUT_STRIDED
    gen = keyed ? _form_gen(m) : (UInt64(0), UInt64(0))
    form = keyed ? _kept_form(m, op, flags, xa, gen) : nothing
    if form === nothing
        form = _call_form(m, h, op, keyed ? flags | _CALL_KEEP_FORM : flags, xa, ya, kw)
        keyed && form[17] < 0 && _keep_form!(m, op, flags, xa, gen, form)
        return _formed_into(m, h, op, flags, xa, ya, wa, kw, form, fit)
    end
    try
        return _formed_into(m, h, op, flags | -form[17], xa, ya, wa, kw, form, fit)
    catch refused
        refused isa _StaleForm || rethrow()
        _forget_forms!(m)
        gen = _form_gen(m)
        again = _call_form(m, h, op, flags | _CALL_KEEP_FORM, xa, ya, kw)
        again[17] < 0 && _keep_form!(m, op, flags, xa, gen, again)
        return _formed_into(m, h, op, flags, xa, ya, wa, kw, again, fit)
    end
end

# The call into the array of a presented form, or its RESULT call (`_formed_call`'s body). `flags` with
# MOJOLEARN_CALL_CHECK_DST for a kept form (the RESULT call takes none: it writes no dst).
function _formed_into(m, h, op::Int64, flags::Int64, xa, ya, wa, kw::_Named, form::Vector{Int64}, fit::Bool)
    (form[8] == _CALL_FORM_RESULT || form[8] == _CALL_FORM_LIST) &&
        return _list_or_value(_call!(m, h, op, flags & ~_CALL_CHECK_DST, xa, ya, fit ? wa : _NO_ARR, kw, nothing, 0, 0,
                                     nothing, true; fit = fit))
    dst, code, held = _form_x_array(form)
    _call!(m, h, op, flags, xa, ya, wa, kw, dst, form[2], code, nothing, false; fit = fit)
    return _x_answer(dst, held)
end

# A plain numeric destination depends on the operation, flags and the admitted input shape.
function _form_key(op::Int64, flags::Int64, xa)
    w = (xa.data::_Desc).words
    return Int64[op, flags, (w[k] for k in 7:6 + Int(w[3]))...]
end

# True when `key` is this call's (`_form_key` without building it: no allocation on the kept path).
function _form_key_is(key::Vector{Int64}, op::Int64, flags::Int64, xa)
    w = (xa.data::_Desc).words
    rank = Int(w[3])
    (length(key) == rank + 2 && key[1] == op && key[2] == flags) || return false
    for axis in 1:rank
        key[2 + axis] == w[6 + axis] || return false
    end
    return true
end

# The model's kept form of this call asked at generation `gen`, else nothing. Under the state's lock.
function _kept_form(@nospecialize(m::Estimator),op::Int64, flags::Int64, xa, gen::Tuple{UInt64,UInt64})
    for (key, g, form) in m.kept_forms      # (the model's few kept forms)
        g == gen && _form_key_is(key, op, flags, xa) && return form
    end
    return nothing
end

function _keep_form!(@nospecialize(m::Estimator),op::Int64, flags::Int64, xa, gen::Tuple{UInt64,UInt64},
                     form::Vector{Int64})
    entry = (_form_key(op, flags, xa), gen, form)
    for i in eachindex(m.kept_forms)        # (a stale form of the same key is replaced in place)
        if m.kept_forms[i][1] == entry[1]
            m.kept_forms[i] = entry
            return nothing
        end
    end
    if length(m.kept_forms) < _FORM_SLOTS
        push!(m.kept_forms, entry)
    else
        m.kept_next = m.kept_next % _FORM_SLOTS + 1
        m.kept_forms[m.kept_next] = entry
    end
    return nothing
end

_forget_forms!(@nospecialize(m::Estimator)) =(empty!(m.kept_forms); m.kept_next = 0; nothing)

# ---- fit

# The y of a fit: AS THE CALLER HOLDS IT (`_y_arg`; ABI 14, core-labels-out row 4): the core routes it by the method's
# schema inputs (labels encoded, targets cast, a y taken as given kept, a forecaster's series in its form) and refuses
# in its words. (Lane thin8-g2, capi-root2 J1: a y given to a method that reads none is sent too; the core ignores it,
# mojolearn_member_call_named `_y_unread`. Deleted: `_fit_y`.)

# FIT by slot (fit!, fit_predict!, fit_transform!, partial_fit!): X (none for a method without X), the y the method
# takes, the weights, the fit keywords (partial_fit's `classes` among them: the header's keyword); the training rows'
# output of fit_predict! / fit_transform! from the same call, in the form the core presents (lane behind-c-b, E2:
# mojolearn_member_call_form, op FIT with the output in the query field: from the settings and THIS input; TEXT labels
# answered in a RESULT field). Lane behind-c-b (E1): EVERY fit and partial step is ONE mojolearn_member_call_named
# (`_call!`): op FIT / PARTIAL_FIT, the fit output (0: none) in the flags' query field, y as held, the keywords (models,
# tensors and byte lists among them) and the dst of the fit output. (Deleted: the mojolearn_member_fit call, its classes
# word, the "given handles" route to call_named and `_fit_result!`, the RESULT fit's own path: three entries chosen
# here by the arguments, now one.)
# (wave 2, box job cpc1-0080) Python's KEYWORD-ONLY X (econml's fit(Y, T, *, X), a forecaster's exogenous X): the
# method's inputs (the core's description, `s.inputs`) read an X and Julia's signature has no positional one, so an `X`
# keyword is the call's X, sent as X and not as a value (it was a value: "_MetaLearner.fit() got an unexpected keyword
# argument 'X'", TLearner / XLearner / DRLearner). A method whose inputs read no X keeps the keyword for the core to
# refuse. Once per call, outside every loop; a NamedTuple without X is built only when X was given so.
function _keyword_x(s::_Method, X, kwargs)
    (X === nothing && (s.inputs & _INPUT.X) != 0) || return X, kwargs
    xk = get(kwargs, :X, nothing)
    (xk === nothing || xk isa _Unset) && return X, kwargs
    return xk, (; (k => v for (k, v) in pairs(kwargs) if k !== :X)...)
end

function _fit!(@nospecialize(m::Estimator), s::_Method, @nospecialize(X), @nospecialize(y), @nospecialize(w),
               @nospecialize(kwargs))
    _usable(s)
    X, kwargs = _keyword_x(s, X, kwargs)
    if s.rich_kw !== nothing && any(k -> (v = get(kwargs, Symbol(k), nothing); v !== nothing && !(v isa _Unset)),
                                    s.array_kw)
        # lane wire-gen2 (lack-a2 W10): a fit GIVEN keyword arrays sends them in the array block (the rich form)
        out = _call_rich(m, s, (), (; kwargs..., X = X, y = y, sample_weight = w), s.rich_kw::_Rich)
        m.fitted = true
        return out
    end
    h = _live(m)
    xa = _x_arg(X, s)
    ya = _y_arg(y)
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    kw = _keywords(kwargs)
    # (the manifest's every-output-a-RESULT fit, RandomTreesEmbedding's fit_transform whose width is known only after the
    # fit: the RESULT asked at once, no form ask; ABI 10, audit-p3-m-trees SHARED NEED 2)
    every_result = s.output == _OUTPUT.result || s.call === :result
    # lane w481: a fit output of a sparse X that keeps its sparse form (fit_transform of Log1pTransformer,
    # TotalCountNormalizer, HighlyVariableGenes): the RESULT asked (no dst; a dense dst is refused by the core for a
    # sparse X), answered in X's sparse form as `_apply`'s transform is (`_sparse_answer`). One compare per fit
    sparse = s.sparse_out && s.fit_output != 0 && xa.dtype == _LAYOUT_SPARSE
    out = _serially(m) do
        every_result && return _call!(m, h, s.op, s.fit_output, xa, ya, wa, kw, nothing, 0, 0, nothing, true; fit = true)
        sparse && return _call!(m, h, s.op, s.fit_output, xa, ya, wa, kw, nothing, 0, 0, nothing, true; fit = true,
                                reader = _sparse_fields)
        # lane adopt-jl-lean (core-forms B2): a fit that returns Python's result object (STL fit's DecomposeResult,
        # the manifest's "result_object") asks the call's RESULT, which holds its fields by Python name: a NamedTuple
        # (was: the fit, then one attribute read of two C calls per field, `_result_object`)
        isempty(s.result_object) ||
            return _call!(m, h, s.op, s.fit_output, xa, ya, wa, kw, nothing, 0, 0, nothing, true; fit = true,
                          reader = r -> _result_tree(_result_read(r)))
        # a fit with no output: the one call, nothing to size
        s.fit_output == 0 && return _call!(m, h, s.op, Int64(0), xa, ya, wa, kw, nothing, 0, 0, nothing, false; fit = true)
        # the training rows' output: THE FORMED CALL (`_formed_call`; audit of lane behind-c-b, the collapse: the form
        # and the call as `_apply` makes them, the answer in the shape the core reports, words 9 .. 17, where it was
        # the member's own form here; TEXT labels and THE LIST FORM a RESULT call read nested)
        _formed_call(m, h, s.op, s.fit_output, xa, ya, wa, kw; fit = true)
    end
    _after_fit!(m)
    sparse && return _sparse_answer(X, out)
    (out === nothing && !every_result) && return m
    return out
end

# What a fit leaves on the model: fitted, and its warnings raised. (Deleted: the labels' dtype, the y form and the text
# classes_ the runtime kept: the core presents every output.)
function _after_fit!(@nospecialize(m::Estimator))
    m.fitted = true
    _has(m.mask, _CAN_NOTICES) && _warn_notices(m)
    return nothing
end

# A RESULT's fields arrive as the method gives them: positions as the core wrote them (from 1, "none" -1), several
# fields in Python's tuple order as a NamedTuple (it iterates as that tuple: `a, b = kneighbors(m, X)`); one field: its
# value. (Lane thin8-g2, core8 g2b J6: the core keeps a RESULT's fields in the schema's output order,
# `_result_in_output_order`; deleted: `_shape_result`, its sort by the manifest's outputs.)

# THE LIST FORM's answer (ABI 15, lane adapters-thin K2): the RESULT call of a fit of several outputs answers the one
# output "<out>" as a LIST of arrays (FIELDS, nested); one output answers the array itself (VALUE). The method answers
# the list or the one array, as scikit-learn does (`_result_value` read it; nothing is counted or cut here).
_list_or_value(out) = out isa NamedTuple && length(out) == 1 ? out[1] : out

# ABI 9: the warnings a fit left (mojolearn_estimator_notice), raised as Julia warnings with the Python warning's
# words, in Python's order; `category` is the Python warning class.
function _warn_notices(@nospecialize(m::Estimator))
    found = Tuple{String,Int64}[]
    _serially(m) do
        count = Ref{Int64}(0)
        rc = ccall(_fp_estimator_notice[], Int64,
                   (Int64, Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                   m.family, m.handle, -1, C_NULL, 0, C_NULL, C_NULL, count)
        _check("estimator_notice", rc)
        for i in 0:count[]-1
            cat = Ref{Int64}(0)
            text = _text_answer("estimator_notice") do buf, cap, len
                ccall(_fp_estimator_notice[], Int64,
                      (Int64, Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                      m.family, m.handle, i, buf, cap, len, cat, C_NULL)
            end
            push!(found, (text, cat[]))
        end
    end
    return _emit_notices(found)
end

# A refused fit: the warnings its members gave before the refusal (the state's mask carries MOJOLEARN_CALL_NOTICES while
# it holds some), raised before the refusal is. The refusal path only.
function _warn_refused(@nospecialize(m::Estimator))
    _has(m.mask, _CAN_NOTICES) || return nothing
    mask = Ref{Int64}(0)
    rc = ccall(_fp_member_capabilities[], Int64, (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               m.family, m.handle, mask, C_NULL, C_NULL)
    rc == 0 && mask[] & _CALL_NOTICES != 0 && _warn_notices(m)
    return nothing
end

"""
    Mojolearn.notice_details(text; operation = "")

What a warning is, for a program: a `Dict` with the fields a refusal has, `"error"` the core's stable identifier
(`"NOT_CONVERGED"` for a fit that stopped before it converged, `""` for a warning about none of the identifiers' conditions),
`"operation"`, `"argument"`, `"reason"`, `"supported"` and `"see"`. `text` is the warning's words (a log record's message),
`operation` what was called (`"Lasso"`), empty to read it from the words. A warning's record carries its identifier as `code`.
"""
function notice_details(text::AbstractString; operation::AbstractString = "")
    words, called = String(text), String(operation)
    r = Ref{Int64}(0)
    GC.@preserve called _check("notice_details", ccall(_fp_notice_details[], Int64, (Cstring, Ptr{UInt8}, Ptr{Int64}), words,
                                                      isempty(called) ? Ptr{UInt8}(C_NULL) : pointer(called), r))
    try
        return Dict{String,String}(String(k) => String(x) for (k, x) in pairs(_result_tree(_result_read(r[]))))
    finally
        ccall(_fp_result_free[], Int64, (Int64,), r[])
    end
end

# The warnings read (text, category word), raised as Julia warnings after the core calls (outside every lock), each record with
# its category and what it is (`code`).
function _emit_notices(found::Vector{Tuple{String,Int64}})
    for (text, cat) in found
        category = 1 <= cat <= length(_NOTICE_CATEGORIES) ? _NOTICE_CATEGORIES[cat] : :Warning
        @warn text category = category code = notice_details(text)["error"]
    end
    return nothing
end

# ABI 11 (THE ONE LIST row 2; mojolearn_result_notice): the warnings a RESULT carries, in Python's order, read 0, 1, ...
# until the core answers category -1 (past the end: no warning, rc 0). Called once per call that kept a RESULT, before
# the RESULT is freed; a RESULT without warnings costs one call.
function _result_notices(r::Int64)
    found = Tuple{String,Int64}[]
    i = Int64(0)
    while true
        cat, len = Ref{Int64}(-1), Ref{Int64}(0)
        _check("result_notice", ccall(_fp_result_notice[], Int64,
                                      (Int64, Int64, Ptr{Int64}, Ptr{UInt8}, Int64, Ptr{Int64}),
                                      r, i, cat, C_NULL, 0, len))
        cat[] < 0 && break
        buf = Vector{UInt8}(undef, len[] + 1)
        _check("result_notice", ccall(_fp_result_notice[], Int64,
                                      (Int64, Int64, Ptr{Int64}, Ptr{UInt8}, Int64, Ptr{Int64}),
                                      r, i, cat, buf, length(buf), len))
        push!(found, (String(resize!(buf, len[])), cat[]))
        i += 1
    end
    return found
end

# The warnings a function gave before the refusal this thread holds (cross_val_score's fits): the refusal's RESULT carries
# them (mojolearn_core_last_error_result). Read right after `_core_error`, in the same task; the refusal path only.
function _refused_notices()
    r = Ref{Int64}(0)
    asked = ccall(_fp_core_last_error_result[], Int64, (Ptr{Int64},), r)
    (asked != 0 || r[] == 0) && return Tuple{String,Int64}[]
    try
        return _result_notices(r[])
    finally
        ccall(_fp_result_free[], Int64, (Int64,), r[])
    end
end

# ---- calls (predict, transform, predict_proba, score, ...)

# A call by slot (predict, transform, score, the query methods, a method without X, a method whose outputs are a
# RESULT): X (or none), the y and weights the method reads (y AS THE CALLER HOLDS IT: SCORE's labels or targets, a label
# transformer's labels; the core casts, encodes or compares), its keywords. Rows outputs in the form the core presents
# (mojolearn_member_call_form: rank, extents, dtype; TEXT labels answered in a RESULT field); a SCORE's number; a
# RESULT's fields read by name (one field: its value; several: a NamedTuple); `reader` the RESULT's presentation for a
# method whose outputs are a RESULT (a grid's candidates: `_candidates`). (Deleted: `_call_y`'s routing.)
function _apply(@nospecialize(m::Estimator), s::_Method, @nospecialize(X), @nospecialize(y), @nospecialize(w),
                @nospecialize(kwargs); reader = _method_value)
    _usable(s)
    X, kwargs = _keyword_x(s, X, kwargs)
    h = _live(m)
    xa = _inout(_x_arg(X, s), s.op)
    flags = s.query >= 0 ? s.query + 1 : Int64(0)
    kw = _keywords(kwargs)  # (lane core-asks item 4: one text given as input_features is the core's list of one)
    # (lane thin8-g2, core9 item 3: a y the C method does not read, KMeans.score(X, y=None), is sent too: every member
    # entry ignores it as Python does. Deleted: the input-mask test here.)
    ya = _y_arg(y)
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    if s.call === :self
        # thin6-g2b (julia_template.py `self_call`): the model from an operation that is not a fit (Sequential.add and
        # its layer verbs, a module's load_state_dict): the call (a RESULT the core keeps read and freed), then the model
        _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true)
        return m
    end
    if s.sparse_out && xa.dtype == _LAYOUT_SPARSE
        # lane wire-gen2 (C60 "output" "same" / "csr"): the answer kept in a RESULT, returned in X's sparse form
        return _sparse_answer(X, _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true;
                                        reader = _sparse_fields))
    end
    if s.call === :names
        # op NAMES (get_feature_names_out, lane W2-GEN feature 3): the RESULT's TEXT field "names", a Vector{String}
        r = _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true)
        names = r isa NamedTuple ? r.names : r
        return names === nothing ? String[] : Vector{String}(names)
    elseif s.call === :scalar
        # lane w660 (julia_template.py `scalar_call`): ONE NUMBER from an operation that is not SCORE (a tree's
        # get_depth / get_n_leaves, Cholesky's profile_jitter). The core keeps it in the RESULT's one field (a count as
        # one rank-0 Int64, else one Float64: core/member_host_door.mojo), read by `_result_value`; the value word when
        # it kept none, as Go's runtime_params.go `scalarAs` reads it. Once per call; SCORE keeps the branch below
        # (no RESULT asked), so no existing method pays for this one.
        value = Ref{Float64}(NaN)
        return _one_number(_call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, value, true), value[],
                           s.output_dtype)
    elseif s.output == _OUTPUT.scalar && s.call !== :result
        value = Ref{Float64}(0.0)
        _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, value, false)
        return value[]
    elseif s.output == _OUTPUT.result || s.call === :result
        # (lane W2-GEN feature 2: several, data-sized, X-less and keyword-sized outputs, every one kept in a RESULT)
        return _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true; reader = reader)
    end
    # THE PRESENTED FORM (lane behind-c-b, E2: mojolearn_member_call_form with this call's own op, flags, X, y and keyword
    # count), then the call into the array of that form (in X's terms: `_form_x_array`), or (TEXT labels; a call whose
    # keywords size its answer) the RESULT field of the call, or (THE LIST FORM, ABI 15, lane adapters-thin K2: a fit of
    # several outputs) the RESULT call's list of arrays. (Deleted: `_split_outputs`, the counts read after the call and
    # the column cut; lane behind-c-b: the X-less rows rule, the `xform` choice of the ask and the keywords rule.)
    # (audit of lane behind-c-b, the collapse: THE FORMED CALL, `_formed_call`, the one copy `_fit!` shares)
    return _serially(() -> _formed_call(m, h, s.op, flags, xa, ya, wa, kw), m)
end

# lane w660: the one number of a `:scalar` call (`_apply`): the RESULT's one field as `_result_value` read it (a rank-0
# field is its element; a one-field NamedTuple its value; a one-element array its element), else `value` (the call's
# value word: the core kept no RESULT). Anything else is no single number, refused as Go's `scalarAs` refuses it.
# `dtype` is the method's described output dtype (`_resolve!`): a COUNT (I64 / I32) given by the value word is an Int64,
# as Go's `scalarAs[int64]` converts it (audit w660a: it came back a Float64); the RESULT's rank-0 Int64 field is
# already one. One compare, once per call.
function _one_number(got, value::Float64, dtype::Int64)
    if got === nothing
        return (dtype == _DTYPE_I64 || dtype == _DTYPE_I32) ? Int64(value) : value
    end
    got = _list_or_value(got)
    got isa Number && return got
    got isa AbstractArray && length(got) == 1 && return first(got)
    throw(MojolearnError(:TypeError, "TypeError: mojolearn: the core answered no single number for this call"))
end

# Python's positional keywords given positionally (the generated method's optional arguments after its inputs, the
# manifest's "python_positional"): merged into the keywords; one not given (`_UNSET`) leaves a keyword of that name as
# it is.
_with_positional(kwargs, given::NamedTuple) = (; kwargs..., (k => v for (k, v) in pairs(given) if !(v isa _Unset))...)

# thin3-g2 (manifest "iterated": LeavePOut.split over split_window; put back after thin2-core, whose split_window
# answers each window's splits as (train, test) pairs): the answer as Julia's LAZY sequence, `_Windows`: the count once
# (`total(model, X; kwargs...)`), then one `window(model, X; start, count)` call per `chunk` splits, as they are
# iterated. Each item is the core's (train, test) Tuple as `_result_value` reads it (positions from 1: the state's
# index base, as every position output of Julia's); nothing is cut or shifted here. Its length is the count.
# (wave 17, julia.log p3split leave_p_out x4: the FIRST window is asked at the call, before the count, so the split's
# own refusal (p at or past the rows, a stored value of another type, a float p) is raised by split as the C call and
# Python's first step raise it, in the split's words; it was deferred to the first iteration and the count's words
# came first. `first` is those items, read once: no extra core call, the first iteration reads them.)
struct _Windows
    model::Any
    X::Any
    window::Any
    chunk::Int
    n::Int
    first::Any
end
Base.IteratorSize(::Type{_Windows}) = Base.HasLength()
# (thin4-g2 audit: the items' type is the core's answer, read as they come: `collect` narrows to it)
Base.IteratorEltype(::Type{_Windows}) = Base.EltypeUnknown()
Base.length(w::_Windows) = w.n
function Base.iterate(w::_Windows, state = (w.chunk, w.first === nothing ? Any[] : w.first, 1))
    start, items, k = state
    if k > length(items)
        start >= w.n && return nothing
        # (driver loop: one core call per window of `chunk` splits)
        items = w.window(w.model, w.X; start = start, count = w.chunk)
        (items === nothing || isempty(items)) && return nothing
        start, k = start + w.chunk, 1
    end
    return (items[k], (start, items, k + 1))
end

function _windows(model, X, kwargs, total, window, chunk::Int)
    items = window(model, X; kwargs..., start = 0, count = chunk)
    count = total(model, X; kwargs...)
    return _Windows(model, X, window, chunk, Int(count isa AbstractArray ? first(count) : count), items)
end

# (Deleted, lane core-asks item 4: `_names_keywords`, get_feature_names_out's input_features given one String or Symbol
# made a list of one here; one text goes UNTYPED (`_pack!`) and the core makes it the list of one where the
# parameter's type takes texts and no str.)

# (lane adopt-jl-lean, core-forms B2: `_result_object`, Python's result object read field by field after the call, is
# deleted: the fit's RESULT holds it, `_fit!`)

# THE PROTOCOL METHODS (the manifest's "protocol": Python's __len__, __iter__, __getitem__) in Julia's own protocol:
# Base.length, Base.iterate and Base.getindex (generated per estimator). Julia counts from 1: model[i] sends i as given
# and the core takes it from the state's base (lane core12: the getitem `ind` is a positions keyword; lane del-g2
# deleted `_From1`, its MOJOLEARN_VALUE_BASE1 mark, which now shifted twice). A ParameterGrid / ParameterSampler (the
# manifest's "grid_candidates", `s.grid`) answers each candidate AS ITS VALUES (lane core-forms B3: the RESULT's fields
# by parameter name; __iter__ a LIST of them), read as a Dict{String,Any} of the caller's values (`_candidates`), a
# model in it the caller's own (`_given`). One call; nothing looked up here. (Deleted, lane adopt-jl-lean: `_grid_of`,
# the second call reading the grid's TREE back, and `_grid_candidate`, the positions looked up into it.)
_protocol_length(@nospecialize(m::Estimator),s::_Method) = Int(_apply(m, s, nothing, nothing, nothing, NamedTuple()))

# A grid candidate RESULT (one: FIELDS by parameter name; the list: a LIST of them) as Python's dicts: Dict{String,Any}
# each, nested dict values Dicts (`dicts`), a model the handle given (`_Given`, mapped by the caller).
_candidates(r::Int64) = _result_tree(_result_read(r); dicts = true)

function _protocol_getindex(@nospecialize(m::Estimator),s::_Method, i::Integer)
    s.grid || return _apply(m, s, nothing, nothing, nothing, (ind = Int64(i),))
    return _given(_apply(m, s, nothing, nothing, nothing, (ind = Int64(i),); reader = _candidates), m,
                  "a grid candidate")
end

function _protocol_iterate(@nospecialize(m::Estimator),s::_Method, st)
    if st === nothing
        # every item at once (one call)
        items = s.grid ? _given(_apply(m, s, nothing, nothing, nothing, NamedTuple(); reader = _candidates),
                                m, "a grid candidate") :
                         _apply(m, s, nothing, nothing, nothing, NamedTuple())
        st = (items, 1)
    end
    items, i = st
    i > length(items) && return nothing
    return (items[i], (items, i + 1))
end

# One member call (lane behind-c-b, E1): ONE mojolearn_member_call_named for every fit, partial step and call: the
# keywords (the core checks them and refuses an unknown one in Python's words), X or none, y and weights as held, the
# one dst `out` (nothing for SCORE and a RESULT) and `value` (SCORE's number). `want_result`: the method's outputs are a
# RESULT, its fields read by name and returned, the result freed; a call given keywords also asks a RESULT (its warnings
# ride on it); any other call asks none, as mojolearn_member_call's body takes it. `fit`: the call is a fit, whose
# warnings `_after_fit!` reads when the kind's mask says so (read once). (Deleted: the mojolearn_member_call branch and
# its keywords / X / RESULT test, the choice of entry.)
function _call!(@nospecialize(m), h,op::Int64, flags::Int64, xa, ya, wa, kw::_Named, out, oc, dst_dtype, value, want_result::Bool;
                fit::Bool = false, reader = _method_value)
    vp = value === nothing ? Ptr{Float64}(C_NULL) : value
    nd = out === nothing ? Int64(0) : Int64(1)
    # (got, notes, noticed): the call's value, the warnings of the RESULT it kept (ABI 11; raised after the call, outside
    # the lock), and whether it left warnings on the state (adapters3, wire6 W6-2). A RESULT is asked when the method's
    # outputs are one or the call has keywords (its warnings ride on it); any other call asks none.
    got, notes, noticed = _serially(m) do
        GC.@preserve out begin
            # the one dst: the rows the core answered (the two-call protocol) and its columns
            shape = Int64[out === nothing ? 0 : size(out, 1), oc]
            dsts = Ptr{Cvoid}[_data_ptr(out)]
            ranks = Int64[out isa AbstractVector ? 1 : 2]
            dtypes = Int64[dst_dtype]
            GC.@preserve shape begin
                shapes = Ptr{Int64}[pointer(shape)]
                _member_call(m, h, op, flags, xa, ya, wa, kw, nothing, nd, dsts, ranks, shapes, dtypes, vp,
                             want_result || !isempty(kw.keys), want_result ? reader : nothing)
            end
        end
    end
    notes === nothing || isempty(notes) || _emit_notices(notes)
    noticed && !(fit && _has(m.mask, _CAN_NOTICES)) && _warn_notices(m)
    return got
end

# THE ONE MEMBER CALL (audit of lane behind-c-b, the collapse: `_call!` (every fit, partial step and call of a slot) and
# `_call_rich` (the rich form) make their C call here, so this runtime holds ONE mojolearn_member_call_named and one
# error and RESULT path): X, y and weights as held, the keywords, the array block `blk` (nothing: none; else the tuple
# (keys, data, ranks, shapes, dtypes) as `_call_rich` lays it out), the dst block (`nd` outputs: `dsts`, `dranks`,
# `dshapes`, `dtypes`; 0: none), `vp` (SCORE's number) and `keep` (ask a RESULT). The RESULT, when one was kept, is read
# by `reader` (the one nested reader's presentation: `_result_value`, `_result_by_name`; nothing: its warnings only) and
# freed on every path. Answers (the reader's value, the RESULT's warnings, whether the call left warnings on the state).
# Called under the state's lock (`_serially`). No allocation for a call without an array block.
function _member_call(m, h, op::Int64, flags::Int64, xa, ya, wa, kw::_Named, blk, nd::Int64, dsts, dranks, dshapes,
                      dtypes, vp, keep::Bool, reader)
    xd, yd, wd = xa.data, ya.data, wa.data
    na = blk === nothing ? Int64(0) : Int64(length(blk[1]))
    kp = na == 0 ? nothing : Ptr{UInt8}[pointer(k) for k in blk[1]]
    dp = na == 0 ? nothing : Ptr{Cvoid}[_data_ptr(d) for d in blk[2]]
    sp = na == 0 ? nothing : Ptr{Int64}[pointer(s) for s in blk[4]]
    result = Ref{Int64}(0)
    noticed = Ref(false)
    GC.@preserve xd yd wd blk kp dp sp dsts dranks dshapes dtypes begin
        _with_named(kw) do n, keys, kinds, numbers, integers, texts, tuples, handles
            rc = ccall(_fp_member_call_named[], Int64,
                       (Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64,
                        Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64},
                        Ptr{Int64}, Ptr{Ptr{UInt8}}, Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64,
                        Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64,
                        Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64, Ptr{Float64},
                        Ptr{Int64}),
                       m.family, h, op, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols,
                       ya.dtype, _ptr(wa), wa.rows, wa.dtype, n, keys, kinds, numbers, integers, texts,
                       tuples, handles, na, na > 0 ? kp : C_NULL, na > 0 ? dp : C_NULL,
                       na > 0 ? blk[3] : C_NULL, na > 0 ? sp : C_NULL, na > 0 ? blk[5] : C_NULL,
                       nd, nd > 0 ? dsts : C_NULL, nd > 0 ? dranks : C_NULL, nd > 0 ? dshapes : C_NULL,
                       nd > 0 ? dtypes : C_NULL, flags | _CALL_NOTICES, vp, keep ? result : Ptr{Int64}(C_NULL))
            # lane predict-cache: a fit, a partial step, any other op or a call with a query word may change a state:
            # the kept presented forms go stale (`_kept_form`); a plain call pays two compares
            _plain_call(op, flags) || _own_changed!(m)
            if rc == 0 || rc == _NOTICED || !(op == _OP_FIT || op == _OP_PARTIAL_FIT)
                noticed[] = _noticed_rc("call_named", rc)
            else
                try
                    _check("call_named", rc)  # (the refusal's words are read before any other core call)
                catch
                    _warn_refused(m)
                    rethrow()
                end
            end
        end
    end
    r = result[]
    r == 0 && return nothing, nothing, noticed[]
    try
        found = _result_notices(r)
        return (reader === nothing ? nothing : reader(r)), found, noticed[]
    finally
        ccall(_fp_result_free[], Int64, (Int64,), r)
    end
end

# ---- attributes by name

"""
    attribute(model, name)

The fitted attribute `name` (its Python name, a Symbol or a String) of a fitted model: a number (a scalar), a Vector
or a Matrix in the dtype the core keeps (an attribute presented as an integer, like `n_iter_`, as Int64), a Vector of
Strings (a text attribute), a Vector of arrays (a list attribute such as an MLP's `coefs_`), an array of the rank the
model's settings give it (a GaussianMixture's `covariances_` by `covariance_type`; a rank-3 attribute is a
3-dimensional array), or a fitted model (a search's `best_estimator_`; a Vector of models for a list such as
`estimators_`): a new model you own, freed like any other. `model.name` is the same. The core refuses an unknown name in
Python's words.
"""
attribute(@nospecialize(m::Estimator), name::Symbol) =attribute(m, String(name))

# ABI 15 (lane adapters-thin, K4): every container attribute ("tuple" / "list" / "csr", "container_rows" included) is
# the core's nested RESULT (MOJOLEARN_PRESENT_RESULT, read by `_attribute_value`, the one nested reader: one container
# per row, each item in its stated type). (thin6-g2, decided item 2: the flat-row read of a "container_rows" attribute,
# `_rows_container` / `_flat_attribute` / `_JL_ITEM_TYPES` and the `:rows` answer, is deleted, as R's was in thin3-g2.)

function attribute(m::Estimator{N}, name::AbstractString) where {N}
    # lane adapt2 (offer.attribute_answer): the class's constant (no read) and an attribute Python builds from a hidden
    # method's JSON document (that method's answer); the model itself (the manifest's "self", lane wire-gen)
    answer = get(_answers(Estimator{N}), name, nothing)
    if answer !== nothing
        answer[1] === :class_value && return answer[2]
        answer[1] === :json_of && return _call_rich(m, answer[2], (), NamedTuple())
        answer[1] === :dense && return _dense(m, _live(m), String(name), answer[2])
    end
    name in _selves(Estimator{N}) && return m
    # EVERY OTHER ANSWER IS THE CORE'S (lane adopt-jl-lean, core-forms B1: mojolearn_estimator_present): a construction
    # value (:param, a dict value a Dict as get_params gives it), a composed object (monitor_), keyed states (fitters_ by
    # causes_), a byte text, a list of byte strings, a container, a model or models, any plain attribute
    return _present(m, _live(m), String(name), answer !== nothing && answer[1] === :param)
end

# A DENSE array attribute (the generated `(:dense, code)` answer: plan `dense_attribute`, chosen at generation) in ONE
# copy, written by the core straight into its Julia Array (audit adopt-jl-lean, AGENTS.md "No refactor adds cost on a
# hot path": through mojolearn_estimator_present it was copied twice, into the RESULT and out): its rank and extents
# (mojolearn_estimator_attribute_shape_n, the state's own: a covariance_type's rank too), then the copy in `code`,
# COLUMN-MAJOR from rank 2 (B6: Julia's own order, no reorder here). Two C calls, as the form ask and read before B1.
function _dense(@nospecialize(m::Estimator), h::Int64, name::String, code::Int64)
    est = _estimator_name(m)  # (the same one String per call as String(N); the body compiled once for every class)
    return _serially(m) do
        rank = Ref{Int64}(0)
        ext = zeros(Int64, _RANK_MAX)
        _check("estimator_attribute_shape_n",
               ccall(_fp_estimator_attribute_shape_n[], Int64, (Cstring, Int64, Cstring, Ptr{Int64}, Ptr{Int64}, Int64),
                     est, h, name, rank, ext, Int64(_RANK_MAX)))
        r = Int(rank[])
        A = Array{_type(code)}(undef, Tuple(Int.(ext[1:r]))...)
        rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
        if length(A) > 0
            GC.@preserve A _check("estimator_attribute",
                ccall(_fp_estimator_attribute[], Int64,
                      (Cstring, Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                      est, h, name, pointer(A), sizeof(A), r >= 2 ? code | _LAYOUT_COLUMN_MAJOR : code, rows, cols,
                      dtype))
        end
        r == 0 ? A[] : A
    end
end

# One TEXT value as a String (a TEXT field of rank 0, or the first of rank 1).
_one_text(x) = x isa AbstractString ? String(x) : String(x[1])

# ONE ATTRIBUTE ANSWER, ONE C CALL (lane adopt-jl-lean, core-forms B1: mojolearn_estimator_present; was the per-answer
# assembly of the manifest's tables, `_compose` / `_text_value` / `_raw_attribute` / `_dict_attribute` / the :keyed
# branch / `_attribute_value` / `_read_present` / `_read_item`, two C calls per read and 1 + 2k for a composed object).
# The RESULT by its form: STATE / STATES / NAMED_STATES the NEW states the core made, wrapped as this runtime's models
# (`_wrap_states`: a model, a Vector of models, a Dict of key => model, the keys as the core answers them); any other the one
# nested reader's value (`_result_value`; `dicts` a construction value's dicts as Dicts), every container's int item an
# Int64 (`_int64_items`), each model the caller gave its own (`_given`). The RESULT freed on every path.
function _present(@nospecialize(m::Estimator),h::Int64, name::String, dicts::Bool = false)
    r = Ref{Int64}(0)
    got = _serially(m) do
        # (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read: its form, fields and
        # "@handles" / "@names" form fields; was present, then the read)
        form0, words0, buf0 = _read_buffers()
        rc = ccall(_fp_estimator_present_read[], Int64,
                   (Int64, Cstring, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Int64, Ptr{UInt8}, Int64),
                   h, name, r, form0, words0, _READ_FIELDS, buf0, length(buf0))
        try
            _check("estimator_present", rc)  # (inside: an answer written before a refused read is freed below)
            rd = _read_finish(r[], form0, words0, buf0)
            form = rd.form
            form[1] == _RESULT_FORM_SHARED_TABLE && return _result_tree(rd)
            if form[1] == _RESULT_FORM_STATE || form[1] == _RESULT_FORM_STATES || form[1] == _RESULT_FORM_NAMED_STATES
                # ("@handles" / "@names": one TEXT value naming the field; core/member_result.mojo writes it rank 1)
                handles = _read_field(rd, _one_text(_read_field(rd, "@handles")))
                families = _read_field(rd, "family")
                keys = try
                    # (numeric keys as the numbers the core states in "@keys"; else the texts of the field named)
                    form[1] != _RESULT_FORM_NAMED_STATES ? nothing :
                    _read_field(rd, haskey(rd.index, "@keys") ? "@keys" : _one_text(_read_field(rd, "@names")))
                catch
                    # (the NEW states are this call's: freed before the refusal is raised)
                    for (hd, f) in zip(handles isa AbstractArray ? vec(handles) : [handles],
                                       families isa AbstractArray ? vec(families) : [families])
                        ccall(_fp_member_free[], Int64, (Int64, Int64), Int64(f), Int64(hd))
                    end
                    rethrow()
                end
                return (handles, families, keys)
            end
            # (wave 17, julia.log `opt.momentum`: a construction value's plain VALUE answer, not nested, is the value
            # itself, as `_result_value` reads it; the dict form read it as Dict("momentum" => 0.0). Only a nested
            # answer, a dict-valued param, keeps its dicts as Dicts)
            plain = form[1] == _RESULT_FORM_VALUE && form[3] != 1
            value = dicts && !plain ? _result_tree(rd; dicts = true) : _result_value(rd)
            return (value,)
        finally
            ccall(_fp_result_free[], Int64, (Int64,), r[])
        end
    end
    got isa AbstractDict && return got
    length(got) == 1 && return _given(_int64_items(got[1]), m, "attribute $name")
    handles, families, keys = got
    models = _wrap_states(m, handles, families)
    keys === nothing && return models
    # NAMED_STATES: the keys as the core answers them, numbers or texts
    return Dict{Any,Any}(k => mo
                         for (k, mo) in zip(keys isa AbstractArray ? vec(keys) : [keys], models isa AbstractArray ?
                                                                                           models : [models]))
end

#   (lane adopt-jl-lean, core-forms B1: `_compose`, a composed object (monitor_) built from 1 + 2k reads by the
#   manifest's "compose", is deleted: the core answers its FIELDS, `_present`)

#   (lane adopt-jl-lean, core-forms B1: `_attribute_value`, the attribute's presented form asked (one call) and then
#   read by kind (a second call, or one per list item), is deleted: mojolearn_estimator_present answers the presented
#   value in one RESULT, `_present`)

# thin4-g2 (audit of thin3-g2, D1 a): a container attribute's "int" items are Julia's Int64, as every one was before
# thin2-core (Lars / LassoLars `active_`: Int64). The core now writes an int item of an int32 / uint8 read in that class
# (core/member_container_result.mojo `container_int_dtype`, for R's integers and MATLAB's classes) and states the read's
# class in "@read_dtype"; Julia's answer does not depend on the read's class (an int item was Int64 for every read), so
# "@read_dtype" is not read here: each rank-0 Int32 / UInt8 item (only an int item has those types in a container
# RESULT: a bool item is Bool, a float Float64, a text String) is widened to Int64. A CSR record's arrays stay as stored.
# Once per container read, over its few items.
_int64_items(x::Union{Int32,UInt8}) = Int64(x)
_int64_items(x::Tuple) = map(_int64_items, x)
_int64_items(x::Vector{Any}) = Any[_int64_items(e) for e in x]
_int64_items(x::NamedTuple) = map(_int64_items, x)
_int64_items(x::AbstractDict) = Dict{Any,Any}(k => _int64_items(e) for (k, e) in x)
_int64_items(x::Dict{String,Any}) = Dict{String,Any}(k => _int64_items(e) for (k, e) in x)  # (a :param's dict value)
_int64_items(x) = x

#   (lane adopt-jl-lean, core-forms B1: `_read_present`, one attribute (or item) copied by its presented kind, is
#   deleted: the present RESULT's fields are read by the one nested reader, `_result_field`)

# (lane adapters-thin K2: `_split_outputs`, the counts read after the call and the column cut, deleted: THE LIST FORM is
# the core's, `_apply` / `_list_or_value`)

#   (lane adopt-jl-lean, core-forms B1: `_read_item`, a list attribute read item by item (two calls each), is deleted:
#   the core answers the list as a LIST in the present RESULT)

# A HANDLE-VALUED attribute (ABI 10, decision (d): mojolearn_estimator_result): each handle the result names is a NEW
# state this call owns, made into a model of ITS class at once (freed by its finalizer like any other). ABI 11
# (decision (m)): the class is the core's answer for the state (mojolearn_estimator_class; the family matching over the
# nested models and the estimator list is gone); if a class cannot be read, every state of the result is freed and the
# core's words raised.
function _state_attribute(@nospecialize(m::Estimator),h::Int64, name::AbstractString)
    result = Ref{Int64}(0)
    handles, families = _serially(m) do
        _check("estimator_result", ccall(_fp_estimator_result[], Int64, (Int64, Cstring, Ptr{Int64}), h, name, result))
        r = result[]
        try
            rd = _result_read(r)  # (lane fields-form: both fields from the one read, no call of their own)
            (_read_field(rd, String(name)), _read_field(rd, "family"))
        finally
            ccall(_fp_result_free[], Int64, (Int64,), r)
        end
    end
    return _wrap_states(m, handles, families)
end

# NEW states the core made (a handle-valued attribute's: `_state_attribute`, `_present`) as this runtime's models of
# their classes (lane adopt-jl-lean: split out of `_state_attribute` unchanged, so the present reader wraps them too):
# a rank-0 handle one model, an array of them a Vector. Every state is freed on a refusal before its model owns it.
function _wrap_states(@nospecialize(m::Estimator),handles, families)
    hs = handles isa AbstractArray ? Int64.(vec(handles)) : Int64[handles]
    fs = families isa AbstractArray ? Int64.(vec(families)) : Int64[families]
    classes = try
        # new states this call owns, not yet shared with another task (the core takes the process lock it needs)
        Symbol[_state_class_name(hd) for hd in hs]
    catch
        for (hd, f) in zip(hs, fs)
            ccall(_fp_member_free[], Int64, (Int64, Int64), f, hd)
        end
        rethrow()
    end
    # each state is owned by its model from `_model` on (its finalizer frees it); a refusal while wrapping state i (its
    # capability read) frees the states not yet wrapped, so no handle of the result is left without an owner
    models = Estimator[]
    for (i, (c, hd, f)) in enumerate(zip(classes, hs, fs))
        try
            push!(models, _model(Estimator{c}, hd, f, Pair{Symbol,Any}[]))
            # a state handed out of a lent state (MixedLM Results.model, a nested clone) borrows the same memory
            # (lane LENT rule (2)): it keeps the parent's lent buffers too
            merge!(models[end].lent, m.lent)
        catch
            for j in i+1:length(hs)
                ccall(_fp_member_free[], Int64, (Int64, Int64), fs[j], hs[j])
            end
            rethrow()
        end
    end
    return handles isa AbstractArray ? models : models[1]
end

# The class of a state the core made (ABI 11, mojolearn_estimator_class: THE TEXT BUFFER PROTOCOL, a NULL buffer asks the
# length): the estimator's Python class name, as a Symbol (the model's type parameter). Called under the state's lock.
_state_class_name(h::Int64) = Symbol(_text_answer("estimator_class") do buf, cap, len
    ccall(_fp_estimator_class[], Int64, (Int64, Ptr{UInt8}, Int64, Ptr{Int64}), h, buf, cap, len)
end)

#   (lane adopt-jl-lean, core-forms B1: `_raw_attribute`, an attribute's or item's bytes as stored (a text, a byte
#   string), is deleted: the core answers them in the present RESULT)

#   (lane adopt-jl-lean, core-forms B1: `_text_value`, a byte attribute decoded by the manifest's text form (NULs cut,
#   bool bytes), is deleted: the core answers the text (TEXT rank 0) or the BOOL / U8 field, `_present`)

#   (lane adopt-jl-lean, core-forms B1: `_attribute_copy`, the mojolearn_estimator_attribute / _attribute_item copy of
#   the deleted readers, is deleted: every attribute is read through mojolearn_estimator_present)

# ---- parameters

"""
    set_params!(model; kwargs...)

scikit-learn's `set_params`: the given values replace or join the model's own and its native state is made again from
them (its constructor checks run again); the model keeps its identity. A fitted model keeps its fit, as scikit-learn's
does (predict answers from it; a partial_fit or a warm start continues it with the new values); where the new values
change what the fit means, the core refuses in its words and the model is left as it was. An unknown name is refused in
the core's words.
"""
function set_params!(m::Estimator{N}; kwargs...) where {N}
    h = _live(m)
    # ABI 14 (lane adapters2; core-params rows 16, 18): ONE call; `a__b` keys, a list member by name and a whole grid
    # (ONE TREE value, as at construction) are the core's to route, check and carry
    trees = _tree_params(Estimator{N})
    plain = (; (k => x for (k, x) in pairs(kwargs) if !(String(k) in trees && (x isa AbstractDict ||
                                                                                  x isa NamedTuple ||
                                                                                  x isa AbstractVector ||
                                                                                  x isa Tuple)))...)
    # (lane thin8-g2, core9 item 3: the core takes a 1-based state's position params in its base at set_params too;
    # deleted: their MOJOLEARN_VALUE_BASE1 marks here)
    v = _keywords(plain)
    for (k, x) in pairs(kwargs)
        haskey(plain, k) && continue
        _pack_tree!(v, String(k), x)
    end
    lent = _lend!(v)        # ABI 11: a new ARRAY / INTEGERS value is lent; it replaces the old one's buffer below
    _serially(m) do
        _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
            rc = ccall(_fp_estimator_set_params[], Int64,
                       (Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                        Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}),
                       h, n, keys, kinds, numbers, integers, texts, tuples, handles)
            _own_changed!(m)  # (lane predict-cache: its kept presented forms go stale, `_kept_form`)
            _check("estimator_set_params", rc)
        end
    end
    for (k, x) in pairs(kwargs)
        x isa _Unset && continue
        i = findfirst(p -> first(p) === k, m.params)
        i === nothing ? push!(m.params, k => x) : (m.params[i] = k => x)
        delete!(m.lent, String(k))          # a replaced value is no longer read by the core
    end
    merge!(m.lent, lent)
    return _read_mask!(m)
end

"""
    get_params(model, name)
    get_params(model)

scikit-learn's `get_params()[name]`: the value the model was made with, else the parameter's default, as the core
keeps it: an Int64, a Float64, a Bool, a String, `nothing` for None, a Tuple or Vector of numbers, a Vector{Int64} (a
list of whole numbers, exact), a Vector{String}, a Vector or Matrix (an array), a Dict; a nested model is the model it
was given. `get_params(model)`: every parameter, by name.
"""
get_params(@nospecialize(m::Estimator), key::Union{Symbol,AbstractString}) =_get_params(m, key)

function _get_params(@nospecialize(m::Estimator),key::Union{Symbol,AbstractString})
    k = String(key)
    h = _live(m)
    kind, number, integer, handle = Ref{Int64}(0), Ref{Float64}(0.0), Ref{Int64}(0), Ref{Int64}(0)
    len = Ref{Int64}(-1)
    buf = Vector{UInt8}(undef, _TEXT_FIRST)
    _serially(m) do
        rc = _get_param(h, k, kind, number, integer, buf, len, handle)
        if rc != 0 && len[] >= length(buf)
            # THE TEXT BUFFER PROTOCOL (mojolearn_estimator_get_param): a buffer too short is refused with nothing
            # written and *text_length set (an unknown key leaves it -1): once more with its length and the NUL
            resize!(buf, len[] + 1)
            rc = _get_param(h, k, kind, number, integer, buf, len, handle)
        end
        _check("estimator_get_param", rc)
    end
    kd = kind[]
    # lane LENT rule (3): a LENT value answers *handle = the address this model lent; then the value is the caller's own
    # object (Python's get_params returns the same object), no element read. Not for a position parameter (its value
    # went 0-based as a copy, and get_params converts what it returns in place)
    if kd == _VALUE.array && handle[] != 0 && !(k in _position_params(typeof(m)))
        held = get(m.lent, k, nothing)
        # (lane wiring-core: a lent described array is held as its `_Desc`; its address is the described array's)
        held isa _Desc && (held = held.keep)
        # (lane w675a: through `_data_ptr`, the address the packer gave, the module's byte for an empty array)
        if held isa AbstractArray && UInt(_data_ptr(held)) == reinterpret(UInt64, handle[])
            i = findfirst(p -> String(first(p)) == k, m.params)
            i === nothing || return last(m.params[i])
        end
    end
    kd == _VALUE.int && return integer[]
    kd == _VALUE.float && return number[]
    kd == _VALUE.bool && return number[] != 0
    kd == _VALUE.str && return String(resize!(buf, len[]))
    kd == _VALUE.None && return nothing
    kd == _VALUE.texts && return _param_texts(m, h, k, len[])
    # lane thin8-g2 (core8 g2 #6): a nested value (a param_grid, param groups) whole, as the core holds it
    # (and a DICT: core9 item 4, the core answers it as a TREE_DICT of its text / number keys and values; deleted: the
    # dict branch of `_param_items`, its text / numeric key split)
    (kd == _VALUE_TREE || kd == _VALUE.dict) && return _tree_julia(_serially(() -> _param_tree(m, h, k), m))
    if kd == _VALUE.estimator || kd == _VALUE.estimator_list
        # the handles the core answers are those given (the core cloned their settings): the models themselves
        i = findfirst(p -> String(first(p)) == k, m.params)
        i === nothing || return last(m.params[i])
        throw(MojolearnError(:NotImplementedError, "NotImplementedError: get_params: $k holds a model this Julia " *
                                                   "model was not given (a loaded or returned model): read it with " *
                                                   "the attribute that holds it"))
    end
    return _param_items(m, h, k, kd, number[], integer[])
end

# THE ELEMENTS of a list, tuple, array, dict or INTEGERS value (ABI 10, mojolearn_estimator_get_param_items: the counts
# get_param answered size the buffers, one call). Its SHAPE is the core's (lane thin8-g2:
# mojolearn_estimator_get_param_shape: rank 2 a matrix of extents (rows, cols), container 1 a tuple). (Deleted: the
# columns taken from the matrix the caller gave and the tuple-or-list rule of the parameter's manifest types.)
function _param_items(m::Estimator{N}, h::Int64, k::String, kind::Int64, number::Float64, count::Int64) where {N}
    rank, extents, container = Ref{Int64}(0), zeros(Int64, 2), Ref{Int64}(0)
    _serially(m) do
        _check("estimator_get_param_shape",
               ccall(_fp_estimator_get_param_shape[], Int64, (Int64, Cstring, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                     h, k, rank, extents, container))
    end
    cols = rank[] == 2 ? Int(extents[2]) : 0
    kind == _VALUE_DATETIMES && return _param_times(m, h, k, cols, count)
    # INTEGERS and (ABI 11) DATETIMES answer their exact int64 elements (a DICT is read whole as a TREE: `_get_params`)
    exact = kind == _VALUE.integers || kind == _VALUE_DATETIMES
    nums = Vector{Float64}(undef, exact ? 0 : count)
    ints = Vector{Int64}(undef, exact ? count : 0)
    n, tlen = Ref{Int64}(0), Ref{Int64}(0)
    # a part not asked for is NULL (not written; an empty Julia vector's pointer need not be NULL, and the core refuses a
    # non-NULL part too short for the value)
    _serially(m) do
        GC.@preserve nums ints _check("estimator_get_param_items",
            ccall(_fp_estimator_get_param_items[], Int64,
                  (Int64, Cstring, Int64, Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{UInt8}, Int64, Ptr{Int64},
                   Ptr{Int64}),
                  h, k, _LAYOUT_COLUMN_MAJOR, isempty(nums) ? Ptr{Float64}(C_NULL) : pointer(nums), length(nums),
                  isempty(ints) ? Ptr{Int64}(C_NULL) : pointer(ints), length(ints), Ptr{UInt8}(C_NULL), 0, n, tlen))
    end
    # (a matrix value is written column-major by the core; lane w712, deleted: permutedims of it here)
    if kind == _VALUE.integers
        return cols > 0 ? reshape(ints, :, cols) : ints
    elseif kind == _VALUE.array
        return cols > 0 ? reshape(nums, :, cols) : nums
    end
    # NUMBERS: a Python tuple where the core answers container 1 (the parameter's stated type), else a list
    return container[] == 1 ? Tuple(nums) : nums
end

# A list of texts, `len` bytes without the last NUL, each ended by its NUL as the core writes them (lane w712; was split
# at the unit separator, which a text may hold). One call.
function _param_texts(@nospecialize(m::Estimator), h::Int64, k::String, len::Int64)
    buf = Vector{UInt8}(undef, len + 1)
    n, tlen = Ref{Int64}(0), Ref{Int64}(0)
    _serially(m) do
        GC.@preserve buf _check("estimator_get_param_items",
            ccall(_fp_estimator_get_param_items[], Int64,
                  (Int64, Cstring, Int64, Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{UInt8}, Int64, Ptr{Int64},
                   Ptr{Int64}),
                  h, k, 0, Ptr{Float64}(C_NULL), 0, Ptr{Int64}(C_NULL), 0, pointer(buf), length(buf), n, tlen))
    end
    return n[] == 0 ? String[] : _split_texts(buf)
end

# A DATETIMES get_params value of `count` elements (`cols` > 0: a matrix of that many columns) in Julia's own ticks
# (ABI 15, lane parity-wiring; adapters-cost W1 left): the core answers milliseconds (unit 8) from Rata Die day 0
# (MOJOLEARN_STRIDED_EPOCH_RATA_DIE); each is wrapped as a DateTime, no arithmetic here (was: nanoseconds since 1970
# shifted and divided per element in this adapter). Read by `get_params(model, key)` and, for a DATETIME_NS field of
# the whole get_params RESULT, by `get_params(model)` (lane adopt-jl-lean: moved out of `_param_items` unchanged).
function _param_times(@nospecialize(m::Estimator),h::Int64, k::String, cols::Integer, count::Integer)
    ticks = Vector{Int64}(undef, count)
    _serially(m) do
        GC.@preserve ticks _check("estimator_get_param_times",
            ccall(_fp_estimator_get_param_times[], Int64,
                  (Int64, Cstring, Int64, Int64, Int64, Ptr{Int64}, Int64, Ptr{Int64}),
                  h, k, Int64(8), Int64(1), _STRIDED_EPOCH_RATA_DIE | _LAYOUT_COLUMN_MAJOR,
                  isempty(ticks) ? Ptr{Int64}(C_NULL) : pointer(ticks), length(ticks), Ptr{Int64}(C_NULL)))
    end
    dts = Dates.DateTime[Dates.DateTime(Dates.UTM(t)) for t in ticks]
    return cols > 0 ? reshape(dts, :, cols) : dts   # (written column-major by the core; lane w712)
end

# ---- a NESTED parameter value read back (lane thin8-g2, core8 g2 #6: mojolearn_estimator_get_param_tree)
#
# The TREE the core holds for `k` (the wire form a caller sends, `_pack_tree!`: per node two int64 words, its kind |
# (child count << 8) and its exact word, one double, one NUL-ended text), sized by a first call, then decoded node by
# node: a DICT a `_TreeDict` of its entries in the core's order (`_tree_julia` makes it a Dict), a LIST a Vector{Any}, a
# TUPLE a Tuple, the leaves Julia's numbers, Strings, Bools and `nothing`. A model inside is the caller's own model of that
# handle (the core answers the handles it was given). Called under the model's lock; one walk of the structure.
struct _TreeDict
    items::Vector{Pair{Any,Any}}
end

function _param_tree(@nospecialize(m::Estimator),h::Int64, k::String)
    n, tlen = Ref{Int64}(0), Ref{Int64}(0)
    tree_read(w, d, t, cap) = ccall(_fp_estimator_get_param_tree[], Int64,
                                    (Int64, Cstring, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{UInt8}, Int64,
                                     Ptr{Int64}),
                                    h, k, n, w, d, t, cap, tlen)
    _check("estimator_get_param_tree", tree_read(C_NULL, C_NULL, C_NULL, 0))
    words, doubles, texts = zeros(Int64, 2 * max(n[], 1)), zeros(Float64, max(n[], 1)), zeros(UInt8, max(tlen[], 1))
    GC.@preserve words doubles texts _check("estimator_get_param_tree",
                                            tree_read(pointer(words), pointer(doubles), pointer(texts), length(texts)))
    # the caller's models inside its value, by the handle the core answers (`_live` was their handle when given)
    models = Dict{Int64,Any}()
    given = findfirst(p -> String(first(p)) == k, m.params)
    function collect_models(x)  # driver-loop: over the caller's value's structure
        if x isa Estimator
            getfield(x, :handle) == 0 || (models[getfield(x, :handle)] = x)
        elseif x isa AbstractDict || x isa NamedTuple || x isa AbstractVector || x isa Tuple || x isa Pair
            x isa AbstractArray{<:Number} || foreach(collect_models, x isa AbstractDict ? values(x) : x)
        end
    end
    given === nothing || collect_models(last(m.params[given]))
    j, at = 0, 1
    function node()  # driver-loop: over the value's nodes
        w0, w1, d = words[2j + 1], words[2j + 2], doubles[j + 1]
        j += 1
        kind, count = w0 & 255, Int(w0 >> 8)
        stop = something(findnext(iszero, texts, at), length(texts) + 1)
        len = kind == _VALUE.str && w1 > 0 ? Int(w1) - 1 : stop - at
        text = String(texts[at:at+len-1])
        at += len + 1
        kind == _VALUE.None && return nothing
        kind == _VALUE.bool && return d != 0
        # (an INT's exact word; an untyped FLOAT the core resolved to INT answers word 0 and its number)
        kind == _VALUE.int && return w1 != 0 ? w1 : Int64(d)
        kind == _VALUE.float && return d
        kind == _VALUE.str && return text
        if kind == _VALUE.estimator
            haskey(models, w1) && return models[w1]
            throw(MojolearnError(:NotImplementedError, "NotImplementedError: get_params: $k holds a model this Julia " *
                                                       "model was not given (a loaded or returned model)"))
        end
        kind == _TREE_DICT && return _TreeDict(Pair{Any,Any}[(key = node(); key => node()) for _ in 1:count])
        kind == _TREE_TUPLE && return Tuple(Any[node() for _ in 1:count])
        kind == _TREE_LIST && return Any[node() for _ in 1:count]
        throw(MojolearnError(:NotImplementedError, "NotImplementedError: get_params: $k holds a nested node of kind " *
                                                   "$kind, which Julia does not read back"))
    end
    return node()
end

# A decoded TREE as Julia's values: a DICT a Dict (String keys when every key is text), a list a Vector, a tuple a Tuple.
function _tree_julia(x)
    if x isa _TreeDict
        vals = Pair{Any,Any}[first(p) => _tree_julia(last(p)) for p in x.items]
        all(p -> first(p) isa String, vals) && return Dict{String,Any}(vals)
        return Dict{Any,Any}(vals)
    end
    x isa Vector{Any} && return Any[_tree_julia(e) for e in x]
    x isa Tuple && return map(_tree_julia, x)
    return x
end

# mojolearn_estimator_get_param (ABI 9 amended: *text_length before *handle)
_get_param(h, k, kind, number, integer, buf, len, handle) =
    ccall(_fp_estimator_get_param[], Int64,
          (Int64, Cstring, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}),
          h, k, kind, number, integer, buf, length(buf), len, handle)

# get_params(model) WHOLE in ONE call (lane adopt-jl-lean, core-forms B4: mojolearn_estimator_get_params, deep 0 as
# the manifest's names were; was one get_param (and its items / shape / tree reads) per name): the RESULT read once
# by the one nested reader (`dicts`: a dict value a Dict, as `_tree_julia` made it), each model the caller's own
# (`_given`; a model this Julia model was not given is left out, as the per-key loop left out its NotImplementedError),
# a LENT value (the core's "@lent.<key>" the address this model lent) the caller's own object, a DATETIMES value in
# Julia's DateTime ticks (`_param_times`, the core's conversion). The core refuses the whole call where a key's read is
# refused (Python raises).
function get_params(m::Estimator{N}) where {N}
    h = _live(m)
    r = Ref{Int64}(0)
    tree = _serially(m) do
        # (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read, its "@lent.<k>"
        # form fields too; was get_params, then the read)
        form0, words0, buf0 = _read_buffers()
        rc = ccall(_fp_estimator_get_params_read[], Int64,
                   (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Int64, Ptr{UInt8}, Int64),
                   h, Int64(0), r, form0, words0, _READ_FIELDS, buf0, length(buf0))
        try
            _check("estimator_get_params", rc)  # (inside: an answer written before a refused read is freed below)
            times = (k, rank, ext) -> _param_times(m, h, k, rank == 2 ? Int(ext[2]) : 0, prod(@view ext[1:rank]))
            rd = _read_finish(r[], form0, words0, buf0)
            t = _result_tree(rd; dicts = true, times = times)
            # the caller's own lent objects: only a key this model lent (a handful), the address compared
            for (k, held) in m.lent  # driver-loop: over the model's lent values
                k in _position_params(typeof(m)) && continue
                held isa _Desc && (held = held.keep)
                held isa AbstractArray && _lent_address(rd, k) == reinterpret(Int64, UInt64(UInt(pointer(held)))) ||
                    continue
                i = findfirst(p -> String(first(p)) == k, m.params)
                i === nothing || (t[k] = last(m.params[i]))
            end
            t
        finally
            ccall(_fp_result_free[], Int64, (Int64,), r[])
        end
    end
    models = _LazyModels(m, nothing)  # (built at the first model met, once for every key)
    out = Dict{Symbol,Any}()
    for (k, v) in tree  # driver-loop: over the model's parameters
        try
            out[Symbol(k)] = _given(v, models, "get_params: $k")
        catch err
            (err isa MojolearnError && err.kind === :NotImplementedError) || rethrow()
        end
    end
    return out
end

# ---- the identity digest and the column (ABI 7)

"""
    fitted_digest(model)

The identity digest of a fitted model: 64 lowercase hex digits over its fitted state, the same string as Python's
`model.digest_`. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs, so the same fit
gives the same digest on the CPU and on every GPU. A model of a `fast` library has none (refused in words).
"""
fitted_digest(@nospecialize(m::Estimator)) =_digest(m, _fp_member_digest, "member_digest")

"""
    training_digest(model)

The digest of a fitted model's training records (iteration counts, losses, convergence): 64 lowercase hex digits,
apart from `fitted_digest`, so a fit that reaches the same model by another path is told apart. Served for every
estimator; a model of a `fast` library has none (refused in words).
"""
training_digest(@nospecialize(m::Estimator)) =_digest(m, _fp_member_training_digest, "member_training_digest")

# The fitted digests (ABI 7 / ABI 10): 64 hex digits and a NUL into a 65-byte buffer, one call.
function _digest(@nospecialize(m::Estimator),fp::Ref{Ptr{Cvoid}}, what::String)
    h = _live(m)
    buf = Vector{UInt8}(undef, 65)
    len = Ref{Int64}(0)
    _serially(m) do
        rc = ccall(fp[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), m.family, h, buf, 65, len)
        _check(what, rc)
    end
    return String(resize!(buf, len[]))
end

"""
    numeric_mode_used(model)

The numeric mode the model runs in: `:identical` or `:fast` (Python's `numeric_mode_used()`). Needs no fit.
"""
numeric_mode_used(@nospecialize(m::Estimator)) =_used(m).mode == _MODE_FAST ? :fast : :identical

"""
    vendor_used(model)

The vendor whose kernels the model runs: `:cpu`, `:metal`, `:cuda` or `:hip` (Python's `vendor_used()`). Needs no fit.
"""
function vendor_used(@nospecialize(m::Estimator))
    v = _used(m).vendor
    return get(_VENDOR_WORDS, Int64(v), :unknown)
end

# mojolearn_member_used (ABI 10): the column the state runs on, from its route record. One call.
function _used(@nospecialize(m::Estimator))
    h = _live(m)
    d, v, mo = Ref{Int64}(-1), Ref{Int64}(-1), Ref{Int64}(-1)
    _serially(m) do
        _check("member_used", ccall(_fp_member_used[], Int64, (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                                    m.family, h, d, v, mo))
    end
    return (device = d[], vendor = v[], mode = mo[])
end

"""
    mojolearn_version()

The version of the Mojolearn package the loaded core library was generated with.
"""
mojolearn_version() = _text_answer("core_version") do buf, cap, len
    ccall(_fp_core_version[], Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), buf, cap, len)
end

# ---- clone (ABI 10, decision (e))

"""
    clone_model(model)

scikit-learn's `clone`: a new, unfitted model with the same parameters (a nested model as the core cloned it when
`model` was made). The model itself is not changed.
"""
function clone_model(m::Estimator{N}) where {N}
    h = _live(m)
    family, state = Ref{Int64}(-1), Ref{Int64}(0)
    # a construction that names the source state: under the state's lock ("THREADS")
    _serially(m) do
        _check("estimator_clone", ccall(_fp_estimator_clone[], Int64, (Int64, Ptr{Int64}, Ptr{Int64}), h, family, state))
    end
    c = _model(Estimator{N}, state[], family[], copy(m.params))
    # the clone's state may read the same lent buffers (ABI 11): the clone holds them too
    merge!(c.lent, m.lent)
    return c
end

# ---- model files (ABI 10; one format, one reader, one writer in the core: the Python package's files)

"""
    save_model(model) -> Vector{UInt8}
    save_model(path, model) -> path

The model file of a fitted model: the bytes the Python package's `save` writes for the same model (a file saved here
loads in Python, and one saved by Python loads here). With a path, the bytes are written there.
"""
function save_model(@nospecialize(m::Estimator))
    h = _live(m)
    # the sizing call keeps the built file on the state until the copy call: the two are one operation of the state
    return _serially(m) do
        _sized_bytes("model_save", false) do buf, cap, len
            ccall(_fp_model_save[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), m.family, h, buf, cap, len)
        end
    end
end
save_model(path::AbstractString, @nospecialize(m::Estimator)) =(write(path, save_model(m)); path)

"""
    load_model(Estimator, bytes; device = nothing) -> model
    load_model(Estimator, path; device = nothing) -> model

A fitted model of the class `Estimator` (`load_model(KMeans, "model.mojolearn")`) from a model file's bytes, or from
the file at `path`, as `save_model` (or the Python package's `save`) wrote it. Name the class the file was saved
from: a file of another class is refused in words. `device`: `nothing` (the loaded library's column), "gpu" or "cpu".
"""
# ABI 11 (decision (m)): the loaded state's CLASS is the core's answer (mojolearn_estimator_class), so a file of another
# class of the same member family (a Ridge file loaded as LinearRegression) is refused here and its state freed.
function load_model(::Type{Estimator{N}}, bytes::AbstractVector{UInt8}; device = nothing) where {N}
    data =bytes isa Vector{UInt8} ? bytes : Vector{UInt8}(bytes)
    word = _device_word(device)
    family, state = Ref{Int64}(-1), Ref{Int64}(0)
    # a construction that runs the member's NEW and IMPORT: the core takes the process-wide lock for every load.
    # ABI 14 (core-state row 21): mojolearn_model_load_as refuses a file of another class in the core's words
    GC.@preserve data _check("model_load", ccall(_fp_model_load_as[], Int64,
                                                 (Ptr{UInt8}, Int64, Int64, Cstring, Ptr{Int64}, Ptr{Int64}), data,
                                                 length(data), word, String(N), family, state))
    m = _model(Estimator{N}, state[], family[], Pair{Symbol,Any}[])
    m.fitted = true
    # ABI 15 (lane old-python-core r2): the load's warnings (a .npy header's invalid escape: DeprecationWarning), kept on
    # the state until its first call or fit, read once here (none: one count call)
    _warn_notices(m)
    return m
end
load_model(::Type{Estimator{N}}, path::AbstractString; device = nothing) where {N} =
    load_model(Estimator{N}, read(path); device = device)

# `device` as the core's device word (ABI 14, lane adapters2; core-admission row 22: mojolearn_device_word): `nothing`
# None (the library's own column), a String / Symbol its text, any other value its repr, which the core refuses in the
# constructor's words. (Deleted: no device word is decided here.)
function _device_word(device)
    word = Ref{Int64}(0)
    rc = if device === nothing
        ccall(_fp_device_word[], Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), C_NULL, 1, word)
    elseif device isa _TextLike
        ccall(_fp_device_word[], Int64, (Cstring, Int64, Ptr{Int64}), String(device), 1, word)
    else
        ccall(_fp_device_word[], Int64, (Cstring, Int64, Ptr{Int64}), replace(repr(device), '\0' => ' '), 0, word)
    end
    _check("device_word", rc)
    return word[]
end

# (thin6-g2: `_model_file_or_refuse`, the refusal of a class without model files by the manifest's "model_file", is
# deleted: the core refuses the save (core/seam_archive.mojo "has no attribute 'save'") and mojolearn_model_load_as the
# load, in its words)

"""
    model_format(bytes)
    model_format(path)

The format tag of a model file ("mojolearn-kmeans-1", ...), read without loading it.
"""
function model_format(bytes::AbstractVector{UInt8})
    data = bytes isa Vector{UInt8} ? bytes : Vector{UInt8}(bytes)
    return _text_answer("model_format") do buf, cap, len
        ccall(_fp_model_format[], Int64, (Ptr{UInt8}, Int64, Ptr{UInt8}, Int64, Ptr{Int64}),
              data, length(data), buf, cap, len)
    end
end
model_format(path::AbstractString) = model_format(read(path))

"""
    mojolearn_column()

The column every model of this session runs on: the loaded core library's `device` (`:cpu` or `:gpu`), `vendor`
(`:cpu`, `:metal`, `:cuda` or `:hip`) and `numeric_mode` (`:identical` or `:fast`). The library is chosen when the
package loads: MOJOLEARN_LIB_NAME when set, else the installed `identical` GPU library whose device is present, else
the CPU column.
"""
mojolearn_column() = _COLUMN[]

function _read_column()
    d, v, mo = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _check("core_column", ccall(_fp_core_column[], Int64, (Ptr{Int64}, Ptr{Int64}, Ptr{Int64}), d, v, mo))
    vendor = get(_VENDOR_WORDS, v[], :unknown)
    return (device = d[] == _DEVICE_GPU ? :gpu : :cpu, vendor = vendor,
            numeric_mode = mo[] == _MODE_FAST ? :fast : :identical)
end

# ---- save and restore

"""
    SavedState

A model's native state as plain Julia data (`save_state`): its estimator, the values it was made with (Julia's own
objects, kept for `params`) and the core's ONE state blob (fitted or not). `Serialization.serialize` writes it like any
Julia value; `restore_state` brings the model back with a library of the same build.
"""
struct SavedState
    estimator::String
    params::Vector{Pair{Symbol,Any}}
    fitted::Bool
    blob::Vector{UInt8}
end

# (lane adopt-jl-lean: `_elem`, the element size an attribute's raw read was sized by, is deleted with `_raw_attribute`)

"""
    save_state(model) -> SavedState

The model's state as the core's blob (ABI 14, core-state row 15: mojolearn_state_save, the one saved-state form of
every language; nothing is walked or exported here).
"""
function save_state(m::Estimator{N}) where {N}
    h = _live(m)
    blob = _serially(m) do
        _sized_bytes("state_save", false) do buf, cap, len
            ccall(_fp_state_save[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), m.family, h, buf, cap, len)
        end
    end
    return SavedState(String(N), copy(m.params), m.fitted, blob)
end

"""
    restore_state(saved::SavedState) -> model

The model the blob holds (mojolearn_state_load: the core refuses another class or another library build in its
words): it predicts, scores and digests as the saved one did.
"""
function restore_state(saved::SavedState; device = nothing)
    N = Symbol(saved.estimator)
    word = _device_word(device)
    family, state = Ref{Int64}(-1), Ref{Int64}(0)
    data = saved.blob
    # (a load: the core takes the process-wide lock itself)
    GC.@preserve data _check("state_load", ccall(_fp_state_load[], Int64,
                                                 (Ptr{UInt8}, Int64, Int64, Cstring, Ptr{Int64}, Ptr{Int64}),
                                                 data, length(data), word, saved.estimator, family, state))
    m = _model(Estimator{N}, state[], family[], copy(saved.params))
    m.fitted = saved.fitted
    return m
end

Base.show(io::IO, s::SavedState) =
    print(io, "SavedState(", s.estimator, ": ", length(s.blob), " bytes, fitted ", s.fitted, ")")

# ---- the public functions (ABI 9; generated wrappers in functions_generated.jl)

mutable struct _Function
    path::String
    id::Int64
    out_names::Vector{String}
    out_kinds::Vector{Int64}
    refused::Union{Nothing,MojolearnError}
    # lane W2-GEN (generated from the manifest): the ARRAY LIST arguments (a Vector of arrays: the key once per item;
    # "named": a Dict / NamedTuple / Pairs of arrays, each keyed "<list>.<name>"), the outputs and values that are
    # positions, and the out= values (value name => output name: the caller's array is that output's dst)
    lists::Vector{String}
    named::Vector{String}
    positions::Vector{String}
    position_params::Vector{String}
    dst_of::Dict{String,String}
    # (thin3-g2: `follows`, the input an output's float64 dtype followed, is gone: mojolearn_function_output_dtypes)
    # (Deleted, lane w630a: `by_key`, the outputs of one RESULT field per key, genfix4 G4-1, whose one output was
    # read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7)
    # ABI 15 (lane adapters-thin, K3; plan output "sizes_outputs"): the sizes outputs the core cuts by, never offered.
    # (Deleted: `splits`, `split_ends`, `split_offsets`, `_per_item_fields`: the cut and the "<list>_<name>_<i>" parsing;
    # lane behind-c-b, E4: `nested`, the outputs the core answers nested in the RESULT: every output the core forms
    # MOJOLEARN_CALL_FORM_RESULT is read by name or, when no field has its name, by the one nested reader.)
    sizes::Vector{String}
    # (thin6-g2: `bools`, the scalar I64 outputs made Bool by the manifest's list, is deleted: the core answers them
    # as MOJOLEARN_DTYPE_BOOL, thin6-core M3)
    # lane wiring-core (parity-main G18 W4): output => (the member family of the state handle it answers, the param
    # whose given model it may be: "" none): check_cv's cv, get_scorer's scorer
    handles::Dict{String,Tuple{Int64,String}}
    # thin3-g2 (thin2-core rows 16-17, plan `state_rows_outputs`): the outputs of NEW state handles the core answers as
    # int64 (family, handle) rows, n x 2 (cross_validate's estimator); their families output is not in the RESULT
    state_rows::Vector{String}
    # (lane behind-c-b, E4: `texts`, the text outputs kept in the RESULT so the core answers them as one TEXT / BOOL
    # value, deleted: mojolearn_function_call_form forms them MOJOLEARN_CALL_FORM_RESULT itself)
    # lane w818 (the manifest's "python_frame"): the params of the column names and dtypes a table may stand for (`_frame_given`)
    frame::Vector{String}
end
_Function(path; lists = String[], named = String[], positions = String[], position_params = String[],
          dst_of = Dict{String,String}(), sizes = String[],
          handles = Dict{String,Tuple{Int64,String}}(), state_rows = String[], frame = String[]) =
    _Function(path, -1, String[], Int64[], _NOT_LOADED,
              String[x for x in lists], String[x for x in named], String[x for x in positions],
              String[x for x in position_params], Dict{String,String}(dst_of),
              String[x for x in sizes],
              Dict{String,Tuple{Int64,String}}(name => (spec[1], isempty(spec[2]) ? "" : "@given." * name)
                                               for (name, spec) in handles), String[x for x in state_rows],
              String[x for x in frame])

# lane wiring-core (parity-main G18 W4): a handle a function answers as the caller's own model when it is the one given
# as that param, `nothing` for 0, else a NEW model of the class the core names (the caller owns it)
function _answered_model(f::_Function, name::String, v, values::NamedTuple, rd)
    fam, mark = f.handles[name]
    if rd !== nothing
        if !isempty(mark) && haskey(rd.index, mark)
            param = Symbol(_one_text(_read_field(rd, mark)))
            mine = get(values, param, nothing)
            mine isa AbstractEstimator || throw(ArgumentError("missing caller model for $param"))
            return mine
        end
        # A newly owned handle is int64. The scalar return word is float64.
        haskey(rd.index, name) && (v = _read_field(rd, name))
    end
    h = Int64(v isa AbstractArray ? first(v) : v)
    h == 0 && return nothing
    return _model(Estimator{Symbol(_state_class_name(h))}, h, fam, Pair{Symbol,Any}[])
end

# A function's outputs as the caller sees them: an output of NEW state handles answered as (family, handle) rows made
# models (thin2-core rows 16-17), the core's sizes outputs (lane adapters-thin K3) left out; layout only
function _shown_outputs(f::_Function, names::Vector{String}, outputs::Vector)
    isempty(f.sizes) && isempty(f.state_rows) && return names, outputs
    cut = Set{String}(f.sizes)
    for name in f.state_rows
        # an output of NEW state handles the caller owns (cross_validate's estimator): row k is (family, handle), each
        # a model of the class the core names (handle 0, a failed fit: nothing). (thin3-g2: the families output and its
        # pairing with the handles are gone: the core answers the rows)
        i = findfirst(==(name), names)
        (i === nothing || outputs[i] === nothing) && continue
        rows = outputs[i]
        rows isa AbstractMatrix || (rows = reshape(vec(rows), 2, :)')   # (a 1 x 2 read as a vector: one row)
        outputs[i] = Any[rows[k, 2] == 0 ? nothing :
                         _model(Estimator{Symbol(_state_class_name(Int64(rows[k, 2])))}, Int64(rows[k, 2]),
                                Int64(rows[k, 1]), Pair{Symbol,Any}[])
                         for k in axes(rows, 1)]
    end
    keep = [k for k in eachindex(names) if !(names[k] in cut)]
    return names[keep], outputs[keep]
end

# lane wire-gen (G2): a function's outputs finished as the manifest says: its "state" outputs (two int64 words: family,
# handle) the models of their class, and its result class's "parts" (Python's nested result object: QPResult.info) a
# NamedTuple of their fields under the part's name. (thin3-g2, thin2-core row 32: its text outputs are no longer decoded
# here: the core answers them as one TEXT value, a String, or as BOOL, an Array of Bools: `_Function`'s `texts`)
function _function_finish(out; states = Dict{String,String}(), parts = Pair{String,Vector{Pair{String,String}}}[])
    names = out isa NamedTuple ? collect(String.(keys(out))) : String[]
    vals = out isa NamedTuple ? Any[v for v in values(out)] : Any[out]
    single = !(out isa NamedTuple)
    if single
        names = [isempty(states) ? "" : first(keys(states))]
    end
    for (i, n) in enumerate(names)
        if haskey(states, n) && vals[i] isa AbstractVector{<:Real} && length(vals[i]) == 2 && vals[i][2] != 0
            vals[i] = _model(Estimator{Symbol(states[n])}, Int64(vals[i][2]), Int64(vals[i][1]), Pair{Symbol,Any}[])
        end
    end
    if !isempty(parts)
        by = Dict(zip(names, vals))
        for (part, fields) in parts
            push!(names, part)
            push!(vals, NamedTuple{Tuple(Symbol(first(f)) for f in fields)}(Tuple(get(by, last(f), nothing)
                                                                                    for f in fields)))
        end
        single = false
    end
    single && return vals[1]
    return NamedTuple{Tuple(Symbol.(names))}(Tuple(vals))
end

# mojolearn_function_output (ABI 9 amended: *length after cap)
_function_output(id, k, buf, len, kind, dtype, rank) =
    ccall(_fp_function_output[], Int64,
          (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
          id, k, buf, length(buf), len, kind, dtype, rank)

# Its id, found ONCE (a call by id looks nothing up), and its visible outputs' names and kinds (schema reads: any
# thread, no lock).
function _resolve!(f::_Function)
    id = Ref{Int64}(-1)
    rc = ccall(_fp_function_find[], Int64, (Cstring, Ptr{Int64}), f.path, id)
    rc != 0 && (f.refused = _core_error("function_find", rc); return f)
    np, na, no, dev, mo, flags = (Ref{Int64}(0) for _ in 1:6)
    rc = ccall(_fp_function_describe[], Int64,
               (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               id[], np, na, no, dev, mo, flags)
    rc != 0 && (f.refused = _core_error("function_describe", rc); return f)
    names, kinds = String[], Int64[]
    for k in 0:no[]-1
        buf = Vector{UInt8}(undef, _TEXT_FIRST)
        len = Ref{Int64}(-1)
        kind, dtype, rank = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
        rc = _function_output(id[], k, buf, len, kind, dtype, rank)
        if rc != 0 && len[] >= length(buf)
            # the text buffer protocol: a short buffer is refused with *length set; once more with its length + NUL
            resize!(buf, len[] + 1)
            rc = _function_output(id[], k, buf, len, kind, dtype, rank)
        end
        rc != 0 && (f.refused = _core_error("function_output", rc); return f)
        push!(names, String(resize!(buf, len[])))
        push!(kinds, kind[])
    end
    f.id, f.out_names, f.out_kinds, f.refused = id[], names, kinds, nothing
    return f
end

# One array of a function (or of a method's array block) as the core takes it: (data, rank, shape, dtype). A number is
# a rank-0 array; every array is DESCRIBED as Julia holds it (`_describe`), the core admits a dense one by pointer and
# converts any other once.
# A bfloat16 eltype: Base has none to name, so it is recognised by its name and size (Core.BFloat16 of Julia 1.11 and
# later, or BFloat16s.BFloat16): a 2-byte bits type named BFloat16. No package is a dependency for it.
_is_bf16(::Type{T}) where {T} = isbitstype(T) && sizeof(T) == 2 && nameof(T) === :BFloat16
_is_bf16(::Any) = false

# ABI 14 (lane adapters2; core-admission rows 1-3), lane last-g2 (core11 py-thin R3: a block entry and a label set are
# admitted from their descriptor): DESCRIBED (`_describe`: any element type, layout and rank, a DateTime array as Rata
# Die milliseconds; the core takes a dense one by pointer, converts any other once and refuses a dtype the function does
# not take in its words). A vector of text labels is the TEXT form (one packing copy). (Deleted: the Float64 / Int64 /
# ComplexF64 / permuting copies; lane last-g2: the dense pointers beside the describer, `_POINTER_CODES`, a core real
# number's one-element array and the PermutedDimsArray parent of rank above 2.)
# (Deleted, lane w691: THE SIZING CALL'S DTYPE WORDS, `_form_dtypes`, this runtime's copy of the block's words with a
# described array's element dtype in place of its MOJOLEARN_LAYOUT_STRIDED word. The sizing call takes the arrays'
# addresses now, ABI 17: the core reads a descriptor's element dtype and a DLPack tensor's shape itself.)

function _function_array(a, key::AbstractString)
    # lane w691 (ABI 17): an owned DLPack tensor goes AS ITSELF (the direct form, rank 0, no shape: the core reads the
    # tensor, in the sizing call and the call); one type test for any other array
    a isa DLPackOwner && return (_DirectHold(a), Int64(0), Int64[], _direct_word(a))
    # lane w791: a sparse matrix (SparseArrays: the extension's method) goes as its descriptor, and so does a function's
    # own sparse answer (the NamedTuple of its CSR parts: splu's L and U), so it goes back in as it came; no copy
    hold = a isa NamedTuple ? _csr_parts_descriptor(a) : _sparse_descriptor(a)
    if hold !== nothing
        d = hold.ref[]
        return (hold, Int64(2), Int64[d.rows, d.cols], _LAYOUT_SPARSE)
    end
    a isa Number && (a = fill(a))
    a isa Tuple && (a = collect(a))
    # (lane w675a: ONE rule of a text array in every language: a one-column matrix of texts is its values; any other goes
    # with its extents, taken by the core as the labels of several outputs (cross_val_predict's y, train_test_split's
    # stratify) and refused by it for every other array)
    a isa AbstractMatrix && size(a, 2) == 1 && _is_text_labels(vec(a)) && (a = vec(a))
    if _is_text_matrix(a)
        t = _text_labels_arg(a)
        return (t.data, Int64(2), Int64[t.rows, t.cols], t.dtype)
    end
    if _is_text_labels(a)
        # ABI 10 (decision (c)): an array of LABELS as text (a metric's y_true / y_pred on str labels): rank 1, the
        # values back to back, each NUL-ended (the TEXT y form, one packing copy; adapters-a-owed: the one text labels
        # test of a y, so a value that is no text among them is the core's to refuse)
        t = _text_labels_arg(a)
        return (t.data, Int64(1), Int64[t.rows], t.dtype)
    end
    a isa AbstractArray || throw(ArgumentError("$key: an array argument is a number, an array or a vector of text " *
                                               "labels; got $(typeof(a))"))
    N = ndims(a)
    N > _RANK_MAX && throw(ArgumentError("$key: an array has at most $_RANK_MAX dimensions"))
    shape = Int64[size(a)...]
    return (_describe(a, key), Int64(N), shape, _LAYOUT_STRIDED)
end

# The Julia array of an output of `rank` and `shape` (dtype code): rank <= 2 column-major (the core writes it so);
# above 2, its row-major memory as an Array of the reversed extents, returned as a PermutedDimsArray view (no copy).
const _IO_DTYPES = (_DTYPE_F32, _DTYPE_F64, _DTYPE_I32, _DTYPE_I64, _DTYPE_U8, _DTYPE_U32, _DTYPE_I8, _DTYPE_C64,
                    _DTYPE_C128, _DTYPE_F16,  # (adapters4, G5-2: float16 fields in their own dtype)
                    # (lane w20-forms, found by the light tier: int16 / uint16 / uint64 in their own eltypes, as _io_type
                    # names them; they were converted to Float64, losing a uint64 above 2^53)
                    _DTYPE_I16, _DTYPE_U16, _DTYPE_U64)

# The Julia eltype of a function output / RESULT field of dtype `code` (the four reals, and lane W2-GEN's U8, U32, I8,
# C64, C128; a DATETIME_NS field is its Int64 nanoseconds).
function _io_type(code::Integer)
    code == _DTYPE_U8 && return UInt8
    code == _DTYPE_U32 && return UInt32
    code == _DTYPE_I8 && return Int8
    code == _DTYPE_C64 && return ComplexF32
    code == _DTYPE_C128 && return ComplexF64
    code == _DTYPE_DATETIME_NS && return Int64
    # adapters4 (genfix4 G4-4 / genfix5 G5-1, G5-2): a float16 model's outputs, attributes and RESULT fields as Float16
    # (before, _type answered UInt8 for it)
    code == _DTYPE_F16 && return Float16
    # (lane r8-cpp-rust: a BF16 output as its raw 16 bits; it fell to _type's UInt8, a buffer of half its bytes)
    code == _DTYPE_BF16 && return UInt16
    # lane doors-data D1: a classifier's classes_ / predict in its labels' own dtype (the core decides and writes it)
    code == _DTYPE_BOOL && return Bool
    code == _DTYPE_I16 && return Int16
    code == _DTYPE_U16 && return UInt16
    code == _DTYPE_U64 && return UInt64
    return _type(code)
end

function _function_dst(code::Integer, rank::Integer, shape::AbstractVector{Int64})
    T = _io_type(code)
    if rank == 0
        return (Vector{T}(undef, 1), Int64(code))
    elseif rank == 1
        return (Vector{T}(undef, shape[1]), Int64(code))
    elseif rank == 2
        return (Matrix{T}(undef, shape[1], shape[2]), Int64(code) | _LAYOUT_COLUMN_MAJOR)
    end
    return (Array{T}(undef, reverse(shape[1:rank])...), Int64(code))
end

_function_value(A, rank) = rank == 0 ? A[1] : rank > 2 ? PermutedDimsArray(A, ndims(A):-1:1) : A

# The caller's out= array as the dst of an output (lane W2-GEN, feature 7): written in place, never copied, and
# described by ITS OWN element type, rank and extents: (buffer, dtype word, rank, extents). A Vector is rank 1, a
# Matrix rank 2 column-major, a PermutedDimsArray(A, (N, ..., 1)) over a dense Array its row-major memory of size(A).
# The core converts the dtype (float32 / float64 / int32 / int64) or refuses it, and refuses another element count or
# shape, in its words (lane core-audit3 C2; deleted, lane del2: this function's eltype and size test against the
# output). Any other container is refused here (it is not one buffer the core can write in place).
function _out_dst(A, name::AbstractString)
    if A isa Vector
        return (A, Int64(_dword(eltype(A))), Int64(1), Int64[length(A)])
    elseif A isa Matrix
        return (A, Int64(_dword(eltype(A))) | _LAYOUT_COLUMN_MAJOR, Int64(2), Int64[size(A, 1), size(A, 2)])
    elseif A isa PermutedDimsArray && parent(A) isa Array && typeof(A).parameters[3] == Tuple(ndims(A):-1:1)
        return (parent(A), Int64(_dword(eltype(A))), Int64(ndims(A)), Int64[size(A)...])
    end
    throw(ArgumentError("out (the output $name) must be an array the core writes in place: a Vector, a Matrix, or " *
                        "for rank above 2 a PermutedDimsArray over an Array of the reversed size"))
end

# lane w818 (the manifest's "python_frame"): a table given for the column names (a NamedTuple of column vectors, as
# Tables.columntable(df) gives it) is its names, and its columns' element types by the names pandas prints (unless given).
# The names and types are read, never the data.
function _frame_given(@nospecialize(values::NamedTuple), columns::Symbol, dtypes::Symbol)
    table, given = get(values, columns, nothing), get(values, dtypes, nothing)
    (table isa NamedTuple && (given === nothing || given isa _Unset)) || return values
    kinds = String[_frame_dtype(Base.nonmissingtype(eltype(c))) for c in table]
    return merge(values, NamedTuple{(columns, dtypes)}((String[String(k) for k in keys(table)], kinds)))
end

function _frame_dtype(@nospecialize(T))
    T === Bool && return "bool"
    (T <: Integer || T <: AbstractFloat) && isconcretetype(T) && return lowercase(string(nameof(T)))
    T isa DataType && nameof(T) in (:Date, :DateTime) && return "datetime64[ns]"
    T isa DataType && nameof(T) === :CategoricalValue && return "category"
    return "object"
end

# ONE CALL of a function: its arrays (nothing or not given: an absent optional one, Python's None), its values (not
# given: the core's default; nothing: None), `extra` (names it has no keyword for: the core refuses them in Python's
# words). Returns its one
# output, or a NamedTuple of its outputs by name (an output absent for these values is nothing).
# (wave 10: `arrays`, `values` and `extra` are @nospecialize: each generated function passes its own NamedTuple types,
# so this body was compiled once per public function; now once, its loops over a few named entries each)
function _function_call(f::_Function, @nospecialize(arrays::NamedTuple), @nospecialize(values::NamedTuple),
                        @nospecialize(extra); tree = nothing)
    _usable(f)
    any(a -> a isa FittedObject, arrays) && ((arrays, values) = _object_beside(arrays, values))  # lane w1325
    isempty(f.frame) || (values = _frame_given(values, Symbol(f.frame[1]), Symbol(f.frame[2])))  # lane w818
    # lane W2-GEN (feature 7): an out= value (the manifest's "dst_of") is not a named value: the caller's array is that
    # output's dst (`_out_dst`), and the call returns it
    given_dst = Dict{String,Any}()
    if !isempty(f.dst_of)
        # (wave 17, julia.log matmul / matmul_bf16 / matmul_int8 / matmul_int15: an out= that is no array is the named
        # value it is, which the core refuses in its words ("out is the dst of the output 'product' ..., not a value");
        # it was this adapter's ArgumentError from `_out_dst`)
        dst_given(k, x) = haskey(f.dst_of, String(k)) && (x === nothing || x isa _Unset || x isa AbstractArray)
        for (k, x) in pairs(values)
            (x === nothing || x isa _Unset) && continue
            dst_given(k, x) && (given_dst[f.dst_of[String(k)]] = x)
        end
        values = NamedTuple{Tuple(k for k in keys(values) if !dst_given(k, values[k]))}(values)
    end
    # (lane thin9-g2, core10 "FOR THE LANGUAGE LANES": the position VALUES go as given, unmarked: the core takes the
    # function's position params from 1 by "__index_base__" below; the per-value MOJOLEARN_VALUE_BASE1 mark shifted them
    # twice. `f.position_params` is the test runners' list of them)
    v = _keywords(values)
    for (k, x) in pairs(extra)
        _pack!(v, String(k), x)
    end
    # lane wiring-core (no adapter shifts an index): the library writes this call's position outputs from 1 and takes
    # its position params from 1
    _pack!(v, "__index_base__", 1)
    akeys, adata, aranks, ashapes, adtypes = String[], Any[], Int64[], Vector{Int64}[], Int64[]
    function push_array!(key::String, a)
        data, rank, shape, dtype = _function_array(a, key)
        push!(akeys, key); push!(adata, data); push!(aranks, rank); push!(ashapes, shape); push!(adtypes, dtype)
    end
    for (k, a) in pairs(arrays)
        (a === nothing || a isa _Unset) && continue
        key = String(k)
        if key in f.lists && (a isa AbstractVector{<:AbstractArray} || a isa Tuple || a isa AbstractDict ||
                              a isa NamedTuple || (a isa AbstractVector && !(eltype(a) <: Real) &&
                                                   !all(e -> e isa _TextLabel, a)))
            # an ARRAY LIST (feature 9): the key once per item, in order; a named list: "<key>.<name>" per item
            items = a isa AbstractDict || a isa NamedTuple ? collect(pairs(a)) : collect(a)
            for item in items
                if item === nothing
                    # lane last-g2 (core11 R7, schema "none_item_text"): a `nothing` item goes as an entry with no data
                    # and RANK 0 (core12: the ONE None form; an empty array, rank 1 of 0 elements, is an array); the
                    # core refuses it in the list's words (waverec's coefficients) or reads it as its spec says
                    push!(akeys, key); push!(adata, nothing); push!(aranks, 0); push!(ashapes, Int64[])
                    push!(adtypes, _DTYPE_F64)
                elseif item isa Pair
                    push_array!(key in f.named ? "$key.$(first(item))" : key, last(item))
                else
                    push_array!(key, item)
                end
            end
        else
            push_array!(key, a)
        end
    end
    if tree !== nothing
        # ABI 15 (lane adapters-thin, K5: `_digest_call`): (structure param, items array list, value): the value as ONE
        # TREE (any leaf kind), its numeric arrays the items list, an ARRAY node's word its item index
        structure, list, value = tree
        items = Any[]
        _pack_tree!(v, structure, value; arrays = items, leaves = true)
        for item in items  # driver-loop: over the value's arrays (its structure)
            push_array!(list, item)
        end
    end
    no = length(f.out_names)
    sranks, sdtypes, sforms = zeros(Int64, no), zeros(Int64, no), zeros(Int64, no)
    sshapes = zeros(Int64, max(no, 1) * _RANK_MAX)
    dsts = Any[nothing for _ in 1:no]
    dranks, ddtypes = zeros(Int64, no), zeros(Int64, no)
    # a given out='s own extents per output (empty: none given); made only for a call given an out= (none otherwise)
    oshapes = isempty(given_dst) ? nothing : Vector{Int64}[Int64[] for _ in 1:no]
    values_out = Vector{Float64}(undef, max(no, 1))
    result = Ref{Int64}(0)
    outputs = Vector{Any}(nothing, no)
    extra_names, extra_vals = String[], Any[]  # (wave 2: the RESULT's fields no output names, by their own names)
    notes = Tuple{String,Int64}[]      # the RESULT's warnings (ABI 11), raised after the call
    refused = nothing                  # the call's refusal, thrown after the call
    # (one call of a function at a time per process unless it is MOJOLEARN_GIL_FREE: the core's process lock, taken in
    # function_run; the sizing call reads no data and takes none)
    let
        GC.@preserve akeys adata ashapes begin
            kp = Ptr{UInt8}[pointer(k) for k in akeys]
            dp = Ptr{Cvoid}[_data_ptr(d) for d in adata]
            sp = Ptr{Int64}[pointer(s) for s in ashapes]
            GC.@preserve kp dp sp sshapes begin _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
                # lane behind-c-b (E4, mojolearn_function_call_form): every output sized AND formed for these values and
                # arrays in one call: its rank, extents and dtype (an output whose dtype follows an input array answered
                # in it) and its form: MOJOLEARN_CALL_FORM_DST (a dst to allocate), _RESULT (read from the RESULT by
                # name), _NONE (absent for these values), _SCALAR (a number, its slot in `values_out`). (Deleted: the
                # mojolearn_function_outputs and mojolearn_function_output_dtypes calls, and the per-output dst rule
                # here: kind, rank -1, extents known, nested, sizes, text outputs.)
                # lane w691 (ABI 17): given the block the call takes, its addresses (dp) included: the core reads a
                # described array's element dtype and a DLPack tensor's shape (this runtime's copy of the words deleted)
                rc = ccall(_fp_function_call_form[], Int64,
                           (Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                            Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64, Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64},
                            Ptr{Ptr{Int64}}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                           f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, length(akeys), kp, dp,
                           aranks, sp, adtypes, sranks, sshapes, sdtypes, sforms)
                _check("function_call_form", rc)
                # an output the core forms MOJOLEARN_CALL_FORM_DST: written by the core into its Julia array (a dtype
                # Julia has no array type for, `_IO_DTYPES`, is read from the RESULT)
                for k in 1:no
                    s = view(sshapes, (k - 1) * _RANK_MAX + 1:k * _RANK_MAX)
                    if sforms[k] == _CALL_FORM_DST && sdtypes[k] in _IO_DTYPES
                        given = get(given_dst, f.out_names[k], nothing)
                        if given === nothing
                            dsts[k], ddtypes[k] = _function_dst(sdtypes[k], sranks[k], s)
                            dranks[k] = sranks[k]
                        else
                            # (out=: its own dtype, rank and extents; the core checks them against the output)
                            dsts[k], ddtypes[k], dranks[k], oshapes[k] = _out_dst(given, f.out_names[k])
                        end
                    elseif (given = get(given_dst, f.out_names[k], nothing)) !== nothing
                        # lane final-adapt (final-core `_check_dsts`): a given out= of an output the core writes into
                        # no dst (data-sized, entry-made, by key, nested, sizes, TEXT) goes to the core all the same,
                        # which refuses it in its words (was silently left unwritten)
                        dsts[k], ddtypes[k], dranks[k], oshapes[k] = _out_dst(given, f.out_names[k])
                    end
                end
                op = Ptr{Cvoid}[_data_ptr(d) for d in dsts]
                shp = Ptr{Int64}[oshapes === nothing || isempty(oshapes[k]) ?
                                 pointer(sshapes, (k - 1) * _RANK_MAX + 1) : pointer(oshapes[k]) for k in 1:no]
                GC.@preserve dsts op shp oshapes begin
                    rc = ccall(_fp_function_call[], Int64,
                               (Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                                Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64, Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64},
                                Ptr{Ptr{Int64}}, Ptr{Int64}, Int64, Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}},
                                Ptr{Int64}, Ptr{Float64}, Int64, Ptr{Int64}),
                               f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, length(akeys), kp, dp,
                               aranks, sp, adtypes, no, op, dranks, shp, ddtypes, values_out, no, result)
                    # (lane predict-cache: a function may fit or change the models it is given: the kept presented
                    # forms go stale, `_kept_form`)
                    _state_may_change()
                    if rc != 0
                        refused = _core_error("function_call", rc)  # (read before any other core call)
                        append!(notes, _refused_notices())
                    end
                end
            end end
        end
        if refused !== nothing
            # what the function warned of before its refusal, then the refusal, as in Python
            isempty(notes) || _emit_notices(notes)
            throw(refused)
        end
        try
            r = result[]
            # the RESULT's fields by name, once (ABI 11: an entry-made output, a per-item output's items, warnings)
            # (lane fields-form: the RESULT's ONE read, mojolearn_result_read: its public names, every field and its form
            # fields ("@present"); was a count call, two name calls per field and three reads per field by name)
            rd = r == 0 ? nothing : _result_read(r)
            fields = rd === nothing ? String[] : _public_names(rd)
            r == 0 || append!(notes, _result_notices(r))
            # audit of lane behind-c-b: an output the CALL left out (a "none_when_result" scalar: CatBoost's learning_rate
            # when has_rate is 0; an "entry_omits" array: lfilter's zf without zi) is known only after the call, in the
            # RESULT's uint8 "@present" (one byte per visible output; the core adds it only when one is absent).
            # mojolearn_function_call_form's MOJOLEARN_CALL_FORM_NONE covers what is absent BEFORE the call; a SCALAR
            # keeps its slot whether it exists or not (header). Lane fields-form: a form field of the one read, listed
            # after the public names (the public names never held it: it was never read), copied with no call.
            present = rd !== nothing && haskey(rd.index, "@present") ? _items_of(_read_field(rd, "@present")) : nothing
            # (lane adapters-thin K3: a nested output by name, from ONE nested read of the RESULT's dotted fields (a cut,
            # a list's items), made the first time an output has no field of its own name; every other output is read
            # once below, not copied a second time)
            tree = nothing
            scalar = 0
            for k in 1:no
                name = f.out_names[k]
                if f.out_kinds[k] == _OUTPUT_KIND_SCALAR
                    scalar += 1
                    # an output absent for these values is `nothing`, as the core forms it (MOJOLEARN_CALL_FORM_NONE: its
                    # scalar's NaN and an absent dst's bytes are not read; lane behind-c-b, E4: was the RESULT's
                    # "@present" read after the call, `_result_present`)
                    (sforms[k] == _CALL_FORM_NONE || (present !== nothing && present[k] == 0)) && continue
                    # (thin6-core M3: a scalar flag output is answered as MOJOLEARN_DTYPE_BOOL; its value word 0 / 1 is a
                    # Bool by that dtype word, no manifest list: thin6-g2 deleted `f.bools`)
                    sdtypes[k] >= 0 && (outputs[k] = sdtypes[k] == _DTYPE_BOOL ? values_out[scalar] != 0 :
                                                     values_out[scalar])
                elseif sforms[k] == _CALL_FORM_NONE || (present !== nothing && present[k] == 0)
                    # (an absent array output: `nothing`)
                elseif dsts[k] !== nothing
                    given = get(given_dst, name, nothing)
                    outputs[k] = given !== nothing ? given : _function_value(dsts[k], sranks[k])
                elseif name in fields
                    # kept in the RESULT (a data-sized, entry-made or text output)
                    outputs[k] = _read_field(rd, name)
                elseif r != 0
                    # a nested output (a cut, a list's items): its value by name (absent for these values: nothing)
                    tree === nothing && (tree = _result_by_name(rd, filter(n -> occursin('.', n), fields)))
                    outputs[k] = get(tree, name, nothing)
                end
                # lane wiring-core (parity-main G14 W3): a scalar I64 flag as a Bool
                haskey(f.handles, f.out_names[k]) && outputs[k] !== nothing &&
                    (outputs[k] = _answered_model(f, f.out_names[k], outputs[k], values, rd))
            end
            # (wave 2, the reader rule of the Go, Rust, Lean and Mojo adapters' every_field) every public RESULT field no
            # output names, and no dotted part of a nested one, is one more output of its own name (lowbit.pack /
            # unpack's w and b beside 'weights', deeponet_backward's branch_weights_0): they were dropped and the call
            # answered `nothing` for 'weights'. One pass over the RESULT's public names, once per call.
            for x in fields  # driver-loop: over the RESULT's public fields (a handful)
                (x in f.out_names || occursin('.', x)) && continue
                push!(extra_names, x)
                push!(extra_vals, _read_field(rd, x))
            end
        finally
            result[] != 0 && ccall(_fp_result_free[], Int64, (Int64,), result[])
        end
    end
    isempty(notes) || _emit_notices(notes)
    no == 1 && isempty(extra_names) && return outputs[1]
    shown, outs = _shown_outputs(f, String[x for x in f.out_names], Any[x for x in outputs])
    if !isempty(extra_names)
        # (the outputs and the fields of their own names together, a NamedTuple read by name)
        shown = vcat(shown, extra_names)
        outs = vcat(outs, extra_vals)
    end
    length(outs) == 1 && return outs[1]
    return NamedTuple{Tuple(Symbol.(shown))}(Tuple(outs))
end

"""
    check_result(result_class; method = nothing)

The check of a RESULT OBJECT (Python's OptimizeResult, QPResult, OverlapResult ... `.check()`): a result object
answers from no fitted model, so nothing is compared; the core's report says why, in its words (genfix3 G3-3: the
check function with estimator `nothing` and the result object's class name).
"""
check_result(result_class::AbstractString; method = nothing) =
    check(nothing; estimator = nothing, method = method === nothing ? _UNSET : method, result_class = String(result_class))

# ---- THE OBJECTS THAT HOLD A FIT (lane w779: scipy.interpolate's classes; functions_generated.jl `_OBJECTS` and
# `_OBJECT_KINDS`, from the manifest's "objects")

# A rule on an argument that is held: its value where the argument `when` is the text `is` ("" always).
struct _ObjectRule
    param::String
    value::Any
    when::String
    is::String
end

# A method: the function it calls, its own arguments (name => the function's), the ones it cannot do without, the ones
# that stand for a held one when given, the names of the function's arrays and values it sends, the object it answers.
struct _ObjectMethod
    slot::_Function
    own::Vector{Pair{String,String}}
    required::Vector{String}
    falls::Vector{String}
    arrays::Vector{String}
    values::Vector{String}
    answers::String
    sets::Vector{_ObjectRule}
    varargs::Bool   # several arguments are the arrays of the one list it takes: s(X, Y)
    # of the object it answers: the outputs held (`numbers`: one integer each), the method's own arguments held from then
    # on, and the held ones it does not get
    keeps::Vector{String}
    numbers::Vector{String}
    replaces::Vector{String}
    drops::Vector{String}
end

# An object's row: whose methods it has, the function called at construction (nothing: none) with these of its
# arguments, the outputs kept (`numbers`: one integer each), the arguments held, their rules.
struct _ObjectRow
    makes::String
    fit::Union{Nothing,_Function}
    fit_arrays::Vector{String}
    fit_values::Vector{String}
    keeps::Vector{String}
    numbers::Vector{String}
    holds::Vector{String}
    defaults::Vector{_ObjectRule}
    # lane w805: the argument for a distribution's name, in whose place the distribution itself may stand ("": none)
    takes_frozen::String
end

# A frozen distribution as the function that takes one by name reads it: (its name, what it holds under that function's
# arguments). A method for each module's `Frozen` (functions_generated.jl).
function _frozen_law end

function _object_law(name::String, text::Symbol, @nospecialize(arguments::NamedTuple))
    given = arguments[text]
    applicable(_frozen_law, given) || throw(ArgumentError("$name takes a distribution's name, or a distribution of one variable"))
    law, held = _frozen_law(given)
    kept = (; (k => v for (k, v) in pairs(held) if v !== nothing)...)
    return merge(arguments, NamedTuple{(text,)}((law,)), kept)
end

"""
    FittedObject

An object that holds what a fit answered and the arguments its methods take, as SciPy's interpolators do: `s =
Interpolate.CubicSpline(x, y)`, then `s(t)`, `s.derivative()`, `s.c`. Each method is one call of a public function with
them.
"""
struct FittedObject
    kind::String
    held::Dict{String,Any}
end
export FittedObject

function _object_rules!(held::Dict{String,Any}, rules::Vector{_ObjectRule}, seen::Dict{String,Any}, over::Bool)
    done = over ? String[] : String[k for (k, v) in held if v !== nothing]
    for r in rules
        (r.param in done || (r.when != "" && get(seen, r.when, nothing) != r.is)) && continue
        held[r.param] = r.value
        push!(done, r.param)
    end
    return held
end

function _object_ask(slot::_Function, arrays::Vector{String}, values::Vector{String}, given::Dict{String,Any})
    pick(names) = (; (Symbol(n) => given[n] for n in names if haskey(given, n))...)
    return _function_call(slot, pick(arrays), pick(values), NamedTuple())
end

function _object_keep!(held::Dict{String,Any}, by::Union{_ObjectRow,_ObjectMethod}, answer)
    for k in by.keeps  # (a function of one output answers it by itself)
        value = answer isa NamedTuple ? answer[Symbol(k)] : answer
        held[k] = k in by.numbers ? Int(first(value)) : value
    end
    return held
end

function _object_new(name::String, @nospecialize(arguments::NamedTuple))
    row = _OBJECTS[name]
    if row.takes_frozen != "" && !(get(arguments, Symbol(row.takes_frozen), "") isa AbstractString)
        dist = arguments[Symbol(row.takes_frozen)]
        dist isa FittedObject && return dist
        arguments = _object_law(name, Symbol(row.takes_frozen), arguments)
    end
    given = Dict{String,Any}(String(k) => v for (k, v) in pairs(arguments) if !(v isa _Unset))
    held = Dict{String,Any}(k => given[k] for k in row.holds if haskey(given, k))
    _object_rules!(held, row.defaults, given, false)
    row.fit === nothing || _object_keep!(held, row, _object_ask(row.fit, row.fit_arrays, row.fit_values, given))
    return FittedObject(row.makes, held)
end

function _object_call(o::FittedObject, name::String, @nospecialize(args), @nospecialize(keywords))
    kind, held = getfield(o, :kind), getfield(o, :held)
    m = _OBJECT_KINDS[kind][name]
    m.varargs && length(args) > 1 && (args = (Tuple(args),))
    length(args) <= length(m.own) || throw(ArgumentError("$kind.$name takes at most $(length(m.own)) arguments"))
    mine = Dict{String,Any}(first(p) => v for (p, v) in zip(m.own, args))
    for (k, v) in pairs(keywords)
        (any(p -> first(p) == String(k), m.own) && !haskey(mine, String(k))) ||
            throw(ArgumentError("$kind.$name got an unexpected argument '$k'"))
        mine[String(k)] = v
    end
    for r in m.required
        haskey(mine, r) || throw(ArgumentError("$kind.$name needs its argument '$r'"))
    end
    given = copy(held)
    for (n, target) in m.own
        haskey(mine, n) && !(n in m.falls && mine[n] === nothing) && (given[target] = mine[n])
    end
    m.answers == "" && _object_rules!(given, m.sets, given, false)  # (derivative(x) is of order 1)
    answer = _object_ask(m.slot, m.arrays, m.values, given)
    m.answers == "" && return answer
    made = Dict{String,Any}(k => v for (k, v) in held if !(k in m.drops))
    for k in m.replaces
        haskey(given, k) && (made[k] = given[k])
    end
    return FittedObject(m.answers, _object_keep!(_object_rules!(made, m.sets, held, true), m, answer))
end

(o::FittedObject)(args...; keywords...) = _object_call(o, "__call__", args, keywords)

# lane w813: an object where a function takes an array (minimize's hess_strategy = BFGS()) is its array of `_OBJECT_GIVEN`
function _function_array(o::FittedObject, key::AbstractString)
    name = get(_OBJECT_GIVEN, getfield(o, :kind), nothing)
    name === nothing && throw(ArgumentError("$key must be an array; got a $(getfield(o, :kind))"))
    return _function_array(getfield(o, :held)[name], key)
end

# lane w1325: what goes with the objects among a call's arrays (`_OBJECT_BESIDE`: a control path's knots and interpolation,
# Cde.cdeint(path, func, z0, t)); an argument the call gives itself stands
function _object_beside(@nospecialize(arrays::NamedTuple), @nospecialize(named::NamedTuple))
    absent(given, key) = (x = get(given, key, nothing); x === nothing || x isa _Unset)
    for a in arrays  # (the arrays as the call gave them)
        a isa FittedObject || continue
        for (argument, held, value) in get(_OBJECT_BESIDE, getfield(a, :kind), Tuple{String,String,Any}[])
            key = Symbol(argument)
            if held == ""
                absent(named, key) && (named = merge(named, NamedTuple{(key,)}((value,))))
            else
                absent(arrays, key) && (arrays = merge(arrays, NamedTuple{(key,)}((getfield(a, :held)[held],))))
            end
        end
    end
    return arrays, named
end

# lane w813: the reference's operators of an object that has them (StateSpace's), each its method (`_OBJECT_OPERATORS`)
function _object_operate(o::FittedObject, operator::Symbol, form::Symbol, args, keywords)
    name = get(_OBJECT_OPERATORS, (getfield(o, :kind), operator, form), nothing)
    name === nothing && throw(ArgumentError("a $(getfield(o, :kind)) has no such operator $operator"))
    return _object_call(o, name, args, keywords)
end

# (an operator of two objects: the first one's method, given what `_OBJECT_OPERANDS` names of the second)
function _object_operate(a::FittedObject, operator::Symbol, b::FittedObject)
    held = getfield(b, :held)
    operand = get(_OBJECT_OPERANDS, getfield(a, :kind), Pair{String,Symbol}[])
    all(haskey(held, name) || name == "dt" for (name, _) in operand) ||
        throw(ArgumentError("no operator $operator of a $(getfield(a, :kind)) and a $(getfield(b, :kind))"))
    return _object_operate(a, operator, :object, (), (; (to => held[name] for (name, to) in operand if haskey(held, name))...))
end

for operator in (:+, :-, :*, :/)
    symbol = QuoteNode(operator)
    @eval Base.$operator(a::FittedObject, b::FittedObject) = _object_operate(a, $symbol, b)
    @eval Base.$operator(a::FittedObject, b::Union{Number,AbstractArray}) = _object_operate(a, $symbol, :value, (b,), (;))
    @eval Base.$operator(a::Union{Number,AbstractArray}, b::FittedObject) = _object_operate(b, $symbol, :reflected, (a,), (;))
end
Base.:-(a::FittedObject) = _object_operate(a, :-, :alone, (), (;))

# lane w1232a (the schema's "spellings"; numpy.poly1d's): p[k], the method's own k and no place counted from 1; p(q), another
# object where the points stand; p == q, by the method where the kind has one, else the same object, as before. (Two equal
# objects have one hash, their kind's.)
Base.getindex(o::FittedObject, k) = _object_operate(o, Symbol("[]"), :value, (k,), (;))
(o::FittedObject)(q::FittedObject; keywords...) =
    isempty(keywords) && haskey(_OBJECT_OPERATORS, (getfield(o, :kind), Symbol("()"), :object)) ?
    _object_operate(o, Symbol("()"), q) : _object_call(o, "__call__", (q,), keywords)
Base.:(==)(a::FittedObject, b::FittedObject) =
    getfield(a, :kind) == getfield(b, :kind) && haskey(_OBJECT_OPERATORS, (getfield(a, :kind), :(==), :object)) ?
    only(_object_operate(a, :(==), b)) != 0 : a === b
Base.hash(o::FittedObject, h::UInt) = hash(getfield(o, :kind), h)

function Base.getproperty(o::FittedObject, s::Symbol)
    name, held = String(s), getfield(o, :held)
    haskey(held, name) && return held[name]
    haskey(_OBJECT_KINDS[getfield(o, :kind)], name) && return (args...; keywords...) -> _object_call(o, name, args, keywords)
    throw(ArgumentError("a $(getfield(o, :kind)) has no '$name'"))
end

Base.propertynames(o::FittedObject) = Tuple(Symbol.(vcat(collect(keys(getfield(o, :held))),
                                                         collect(setdiff(keys(_OBJECT_KINDS[getfield(o, :kind)]), ["__call__"])))))
Base.show(io::IO, o::FittedObject) = print(io, "<mojolearn ", getfield(o, :kind), ">")

# lane w1232a (the schema's "ready"): an object that needs no argument is a value of its module, Odr.unilinear, as the
# reference's. Its fit is called when it is first used, so loading the package calls nothing.
struct _ReadyObject
    name::String
    made::Base.RefValue{Union{Nothing,FittedObject}}
end
_ReadyObject(name::String) = _ReadyObject(name, Ref{Union{Nothing,FittedObject}}(nothing))
function _ready(r::_ReadyObject)
    made = getfield(r, :made)
    made[] === nothing && (made[] = _object_new(getfield(r, :name), NamedTuple()))
    return made[]::FittedObject
end
_function_array(r::_ReadyObject, key::AbstractString) = _function_array(_ready(r), key)
Base.getproperty(r::_ReadyObject, s::Symbol) = getproperty(_ready(r), s)
Base.propertynames(r::_ReadyObject) = propertynames(_ready(r))
Base.show(io::IO, r::_ReadyObject) = print(io, "<mojolearn ", getfield(r, :name), ">")

# lane w1332 (the schema's "family"): a base class of objects, by the kinds that are of it: x in Sparse.spmatrix
struct _ObjectFamily
    kinds::Vector{String}
end
Base.in(x, family::_ObjectFamily) = false
Base.in(x::FittedObject, family::_ObjectFamily) = getfield(x, :kind) in family.kinds
Base.in(x::_ReadyObject, family::_ObjectFamily) = _ready(x) in family
Base.show(io::IO, family::_ObjectFamily) = print(io, "<mojolearn base class of ", join(family.kinds, ", "), ">")

# ---- THE ONE NESTED RESULT READER (ABI 15, lane adapters-thin K1; capi/mojolearn_core.h mojolearn_result_form, the
# "@nesting" grammar of core/result_store.mojo). Once per call that keeps a RESULT: one form call, the public names
# (mojolearn_result_count / _name: the core leaves out every '@' field and the notices), each field read once.
#   VALUE (not nested)  the one field itself (rank 0 a number, a rank-0 TEXT one String, DTYPE_NONE `nothing`, else an
#                       array: `_result_field`)
#   FIELDS / nested     a NamedTuple of the fields by name in the core's order (a mapping with a digit key a Dict with
#                       Int keys), dotted names nested, the paths "@nesting" lists made Vectors / Tuples of their items
#   CSR                 the Vector of its three arrays (data, indices, indptr) as stored (`_csr_items`)
# Every container attribute, list answer, nested_result method and cut / list function output arrives this way.
# (Deleted: `_result_fields`' one-field rule, `_result_names`' '@' / notices filter, `_nest`, `_contain`,
# `_split_outputs` x2, `_per_item_fields`.)
# THE ONE READ OF A RESULT (lane fields-form; capi/mojolearn_core.h mojolearn_result_read): its form words (`form`, as
# mojolearn_result_form's: form[1] the answer form, form[2] the public count, form[3] nested), the public field names
# in the core's order (`names`), then its '@' form fields ("@nesting", "@handles", "@names", "@present", ...), each
# with its directory words (dtype, rank, extents, stored bytes, their address). ONE call for a RESULT of up to 16
# fields and 1024 name bytes, two for a larger one. A listed field of rank 0 or 1 (and every TEXT / NONE / ESTIMATOR
# field) is copied once from its stored bytes with no further C call; a matrix or higher rank is asked of the core by
# name in Julia's column-major order (one call, as before: the core writes the layout). (Was mojolearn_result_form, a
# count call, two name calls per field and three get / shape calls per field.)
struct _ResultRead
    r::Int64
    form::Vector{Int64}
    names::Vector{String}  # public fields, then the form fields
    words::Vector{Int64}
    index::Dict{String,Int}
end

# The address "@lent.<k>" of a get_params RESULT (the caller's memory the core reads), or 0 when the core wrote none
# (the key's value is not lent). Lane fields-form: a form field of the RESULT's one read (no call; was a shape probe
# and the field's read by name); absent from the read: 0.
function _lent_address(rd::_ResultRead, k::String)
    at = "@lent." * k
    haskey(rd.index, at) || return Int64(0)
    v = _read_field(rd, at)
    return v isa Integer ? Int64(v) : Int64(0)
end

const _READ_FIELDS = 16
const _READ_NAMES = 1024

function _result_read(r::Int64)
    form, words, buf = _read_buffers()
    _check("result_read", ccall(_fp_result_read[], Int64, (Int64, Ptr{Int64}, Ptr{Int64}, Int64, Ptr{UInt8}, Int64),
                                r, form, words, _READ_FIELDS, buf, length(buf)))
    return _read_finish(r, form, words, buf)
end

# The first read's buffers (form words, _READ_FIELDS fields' words, _READ_NAMES name bytes): for `_result_read`, or the
# answer-and-read entries (mojolearn_estimator_present_read / _get_params_read) that fill them with the call.
_read_buffers() = (zeros(Int64, _RESULT_READ_WORDS), zeros(Int64, _RESULT_FIELD_WORDS * _READ_FIELDS),
                   Vector{UInt8}(undef, _READ_NAMES))

# The read from a first one already made into `form`, `words`, `buf`: the second read only when the capacity was short.
function _read_finish(r::Int64, form::Vector{Int64}, words::Vector{Int64}, buf::Vector{UInt8})
    if form[7] == 0
        # (the capacity was short: the sizes the core answered, then the whole read)
        n = max(form[2] + form[5], 1)
        words = zeros(Int64, _RESULT_FIELD_WORDS * n)
        buf = Vector{UInt8}(undef, max(form[6], 1))
        _check("result_read", ccall(_fp_result_read[], Int64,
                                    (Int64, Ptr{Int64}, Ptr{Int64}, Int64, Ptr{UInt8}, Int64),
                                    r, form, words, n, buf, length(buf)))
        form[7] == 0 && throw(ErrorException("mojolearn core: result_read answered no directory"))
    end
    listed = Int(form[2] + form[5])
    names = Vector{String}(undef, listed)
    index = Dict{String,Int}()
    start = 1
    for i in 1:listed  # driver-loop: over the RESULT's fields, once per RESULT
        stop = Int(words[_RESULT_FIELD_WORDS * (i - 1) + 1])  # the byte offset just past its NUL
        names[i] = String(buf[start:stop-1])
        index[names[i]] = i
        start = stop + 1
    end
    return _ResultRead(r, form, names, words, index)
end

# The public names of a read, in the core's order.
_public_names(rd::_ResultRead) = rd.names[1:Int(rd.form[2])]

function _result_value(r::Int64)
    return _result_value(_result_read(r))
end

function _result_value(rd::_ResultRead)
    form = rd.form
    names = _public_names(rd)
    nested = form[3] == 1
    if form[1] == _RESULT_FORM_VALUE && !nested
        return isempty(names) ? nothing : _read_field(rd, names[1])
    end
    value = _result_tree(rd)
    return form[1] == _RESULT_FORM_CSR ? _csr_items(value) : value
end

# The RESULT's top-level values by name (a function's nested outputs, a rich call's outputs): one nested read. A RESULT
# handle is read once first: `_member_call` hands its reader the handle (`_call_rich`'s reader; wave 2: the missing
# Int64 method was a MethodError on every rich call that kept a RESULT, 15 Julia member cases)
_result_by_name(r::Int64) = _result_by_name(_result_read(r))

# A rich call's RESULT (`_call_rich`'s reader): its outputs by name and the core's "@present" bytes (one per output in
# the method's output order, 0: absent in this call; nothing when the core marked none). One read of the RESULT
function _rich_read(r::Int64)
    rd = _result_read(r)
    present = haskey(rd.index, "@present") ? _items_of(_read_field(rd, "@present")) : nothing
    return (_result_by_name(rd), present)
end

function _result_by_name(rd::_ResultRead, names::Vector{String} = _public_names(rd))
    value = _result_tree(rd, names)
    value isa NamedTuple && return Dict{String,Any}(String(k) => v for (k, v) in pairs(value))
    value isa AbstractDict && return Dict{String,Any}(string(k) => v for (k, v) in value)
    return Dict{String,Any}("" => value)
end

# Field `name` of a read as `_result_field` answers it: a listed TEXT / NONE / ESTIMATOR field, or one of rank 0 or 1
# stored in a dtype Julia keeps as it is (BOOL as its bytes), copied from its stored bytes with no C call; any other
# (a matrix or higher rank: the core writes Julia's column-major order; a dtype read as Float64; a field the read does
# not list) read by name as before.
function _read_field(rd::_ResultRead, name::String; times = nothing)
    i = get(rd.index, name, 0)
    i == 0 && return _result_field(rd.r, name; times = times)
    w = @view rd.words[_RESULT_FIELD_WORDS*(i-1)+1:_RESULT_FIELD_WORDS*i]
    dtype, rank, nbytes, addr = w[2], w[3], w[12], w[13]
    if dtype >= 0 && (dtype & _LAYOUT_DEVICE) != 0
        # lane w687 (L4; ABI 17): a field on the device (a run on CUDA / ROCm tensors given no output arrays): the
        # core's DLPack export, owned (one bit test per field, once per RESULT)
        managed = Ref{Int64}(0)
        _check("result_dlpack", ccall(_fp_result_dlpack[], Int64, (Int64, Cstring, Int64, Ptr{Int64}), rd.r, name,
                                      Int64(0), managed))
        return DLPackOwner(Ptr{Cvoid}(UInt(managed[])))
    end
    if dtype == _DTYPE_TEXT
        buf = Vector{UInt8}(undef, nbytes)
        nbytes > 0 && unsafe_copyto!(pointer(buf), Ptr{UInt8}(UInt(addr)), nbytes)
        return rank == 0 ? _one_text(buf) : _shaped_texts(_split_texts(buf), rank, w[4], w[5])
    end
    dtype == _DTYPE_NONE && return nothing
    if dtype == _DTYPE_ESTIMATOR
        n = rank == 0 ? 1 : Int(prod(@view w[4:3+rank]))
        nbytes == 8n || return _result_field(rd.r, name; times = times)
        hs = Vector{Int64}(undef, n)
        n > 0 && unsafe_copyto!(pointer(hs), Ptr{Int64}(UInt(addr)), n)
        return rank == 0 ? _Given(hs[1]) : _Given.(hs)
    end
    (times !== nothing && dtype == _DTYPE_DATETIME_NS) && return _result_field(rd.r, name; times = times)
    # (lane w8-core: a DATETIME / TIMEDELTA field is its Int64 ticks, its unit word w[15] beside them; lane w712: a BOOL
    # field's bytes, 0 or 1, are Julia's Bools as they are; deleted: a second pass and copy into a BitArray)
    code = dtype in _TICK_DTYPES ? _DTYPE_I64 : dtype
    if rank <= 1 && w[14] == 0 && (code == _DTYPE_BOOL || code in _IO_DTYPES || dtype == _DTYPE_DATETIME_NS)
        n = rank == 0 ? 1 : Int(w[4])
        T = _io_type(code)
        A = Vector{T}(undef, n)
        nbytes == n * sizeof(T) || return _result_field(rd.r, name; times = times)
        n > 0 && unsafe_copyto!(Ptr{UInt8}(pointer(A)), Ptr{UInt8}(UInt(addr)), nbytes)
        return _function_value(A, rank)
    end
    return _result_field(rd.r, name; times = times)
end

# The fields placed by their dotted names (a mapping node is a Vector of name => value pairs, in the core's order), then
# the "@nesting" paths applied deepest first (the root "" last), then every mapping made Julia's: a NamedTuple, or with
# `dicts` (a caller's dict values: get_params, a grid candidate) a Dict as the old tree reader made it (String keys when
# every key is a text). The path segments stay encoded until `_finish` decodes each key (`_key`).
# (lane fields-form: over the RESULT's one read, `_result_read`: its public names (or `names`, a part of them), each
# field `_read_field`'s, and the nesting from its form fields)
function _result_tree(rd::_ResultRead, names::Vector{String} = _public_names(rd); dicts::Bool = false, times = nothing)
    if rd.form[1] == _RESULT_FORM_SHARED_TABLE
        isempty(names) && return Dict{Any,Any}()
        table = _read_field(rd, first(names))
        return Dict(_key(n) => table for n in names)
    end
    root = Pair{String,Any}[]
    for n in names  # driver-loop: over the RESULT's fields (once per call)
        node = root
        parts = split(n, '.')
        for p in @view parts[1:end-1]
            node = _child!(node, String(p))
        end
        push!(node, String(parts[end]) => _read_field(rd, n; times = times))
    end
    return _finish(rd.form[3] == 1 ? _nesting!(rd, root; typed = dicts) : root, dicts)
end

# A handle the caller GAVE (a MOJOLEARN_DTYPE_ESTIMATOR field): mapped to the caller's own model by `_given`.
struct _Given
    handle::Int64
end

# The caller's models inside a value it gave (an Estimator, or one inside a Dict / NamedTuple / Vector / Tuple / Pair),
# by the handle each had when given (the core answers that handle). Once per read; over the given value's structure.
function _given_models!(models::Dict{Int64,Any}, x)
    if x isa Estimator
        getfield(x, :handle) == 0 || (models[getfield(x, :handle)] = x)
    elseif x isa AbstractDict || x isa NamedTuple || x isa AbstractVector || x isa Tuple || x isa Pair
        # driver-loop: over the caller's value's structure
        x isa AbstractArray{<:Number} || foreach(e -> _given_models!(models, e), x isa AbstractDict ? values(x) : x)
    end
    return models
end
_given_models(@nospecialize(m::Estimator)) =foldl((d, p) -> _given_models!(d, last(p)), m.params; init = Dict{Int64,Any}())

# Every `_Given` of a read value made the caller's own model (`models`, `_given_models`); a handle this model was not
# given is refused in the old reader's words (`what`: the read). Once per read, over the value's structure.
# (audit adopt-jl-lean: `models` given as the model is built into its Dict at the FIRST handle met and kept for the
# rest of the walk, `_LazyModels`; was rebuilt from the model's values at every handle, once per element of a list.)
mutable struct _LazyModels
    m::Estimator
    d::Union{Nothing,Dict{Int64,Any}}
end
_models(l::_LazyModels) = l.d === nothing ? (l.d = _given_models(l.m)) : l.d
_models(d::AbstractDict) = d
_given(x, m::Estimator, what::AbstractString) = _given(x, _LazyModels(m, nothing), what)

function _given(x, models, what::AbstractString)
    if x isa _Given
        # (`models` a Dict, or the model whose given values hold them: read only when a handle is met)
        found = get(_models(models), x.handle, nothing)
        found === nothing || return found
        throw(MojolearnError(:NotImplementedError, "NotImplementedError: $what holds a model this Julia model was " *
                                                   "not given (a loaded or returned model)"))
    end
    x isa NamedTuple && return map(e -> _given(e, models, what), x)
    x isa Dict{String,Any} && return Dict{String,Any}(k => _given(e, models, what) for (k, e) in x)
    x isa AbstractDict && return Dict{Any,Any}(k => _given(e, models, what) for (k, e) in x)
    x isa Tuple && return map(e -> _given(e, models, what), x)
    x isa Vector{Any} && return Any[_given(e, models, what) for e in x]
    x isa AbstractVector{_Given} && return Any[_given(e, models, what) for e in x]
    return x
end

function _child!(node::Vector{Pair{String,Any}}, key::String)
    i = findfirst(p -> first(p) == key, node)
    i === nothing || return last(node[i])::Vector{Pair{String,Any}}
    child = Pair{String,Any}[]
    push!(node, key => child)
    return child
end

# The node at `key` of a mapping (an absent item: an empty mapping), or item `key` of a list already made.
function _node_at(node, key::String)
    if node isa Vector{Pair{String,Any}}
        i = findfirst(p -> first(p) == key, node)
        return i === nothing ? Pair{String,Any}[] : last(node[i])
    end
    return node[parse(Int, key) + 1]
end

function _place!(node::Vector{Pair{String,Any}}, key::String, value)
    i = findfirst(p -> first(p) == key, node)
    i === nothing ? push!(node, key => value) : (node[i] = key => value)
    return node
end

_items_of(x) = x === nothing ? Any[] : x isa AbstractArray ? Any[e for e in vec(x)] : Any[x]

# `typed` (a caller's own values: get_params, a grid candidate; audit adopt-jl-lean): a LIST / TUPLE whose items are ONE
# numeric field keeps the dtype the core answered (Vector{Float64} / Vector{Int64}, or a Tuple of them), as the per-key
# get_params read gave it; was made a Vector{Any} of its elements. No copy (`vec` of a Vector is itself).
function _nesting!(rd::_ResultRead, root; typed::Bool = false)
    # (lane fields-form: the three nesting form fields from the RESULT's one read, no call; was each read by name)
    paths = _items_of(_read_field(rd, "@nesting"))
    forms = _items_of(_read_field(rd, "@nesting_forms"))
    counts = _items_of(_read_field(rd, "@nesting_counts"))
    # (the core lists the deepest paths first; lane w712, deleted: the sort of them by depth here)
    for k in eachindex(paths)  # driver-loop: over the RESULT's nesting paths (a handful per call)
        path = String(paths[k])
        parent, key, node = nothing, "", root
        for seg in (isempty(path) ? SubString{String}[] : split(path, '.'))
            # (audit core-forms EMPTY MAPPING: a mapping on the way that holds no field yet is made and placed, so an
            # empty dict inside a dict that holds nothing else is not lost)
            parent, key = node, String(seg)
            node = node isa Vector{Pair{String,Any}} ? _child_any!(node, key) : _node_at(node, key)
        end
        n = Int(counts[k])
        form = Int(forms[k])
        if form == _NESTING_MAPPING
            # MOJOLEARN_NESTING_MAPPING (count 0): an EMPTY mapping at that path (was made a list of 0 items)
            made = Pair{String,Any}[]
        else
            # a container's items by position (an item with no field an empty mapping); a leaf field's elements
            items = node isa Vector{Pair{String,Any}} ? Any[_node_at(node, string(i)) for i in 0:n-1] :
                    (typed && node isa AbstractArray{<:Real}) ? vec(node) :
                    node isa AbstractArray ? Any[e for e in vec(node)] : Any[node]
            made = form == _NESTING_TUPLE ? Tuple(items) : items
        end
        parent === nothing ? (root = made) : _place!(parent, key, made)
    end
    return root
end

# The node at `key` of a mapping, made and placed (an empty mapping) when absent.
function _child_any!(node::Vector{Pair{String,Any}}, key::String)
    i = findfirst(p -> first(p) == key, node)
    i === nothing || return last(node[i])
    child = Pair{String,Any}[]
    push!(node, key => child)
    return child
end

# THE KEY SEGMENTS (header beside MOJOLEARN_NESTING_MAPPING), decoded by the core (mojolearn_result_key): a segment as
# the key it encodes, by its value kind: an Int (a list position, an int dict key) or a Bool from the key's integer,
# `nothing`, and a String or a float's repr from the key's text, read only when the decoding changed the segment (a
# second call). One call per segment; the grammar is the core's.
function _key(k::String)
    kind, integer, len = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _check("result_key", ccall(_fp_result_key[], Int64,
                               (Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{UInt8}, Int64, Ptr{Int64}),
                               k, sizeof(k), kind, integer, C_NULL, 0, len))
    kind[] == _VALUE.int && return integer[]
    kind[] == _VALUE.bool && return integer[] != 0
    kind[] == _VALUE.None && return nothing
    text = k
    if len[] != sizeof(k)
        buf = Vector{UInt8}(undef, len[] + 1)
        _check("result_key", ccall(_fp_result_key[], Int64,
                                   (Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{UInt8}, Int64, Ptr{Int64}),
                                   k, sizeof(k), C_NULL, C_NULL, buf, length(buf), len))
        text = String(resize!(buf, len[]))
    end
    return kind[] == _VALUE.float ? parse(Float64, text) : text
end

# A placed tree made Julia's: a mapping a NamedTuple of its (text) keys, a Dict where a key is not a text (an Int key
# from digits, a decoded number / Bool / nothing key); with `dicts`, every mapping a Dict (Dict{String,Any} when every
# key is a text, as `_tree_julia` made a caller's dict).
function _finish(x, dicts::Bool = false)
    if x isa Vector{Pair{String,Any}}
        ks = Any[_key(first(p)) for p in x]
        vals = Any[_finish(last(p), dicts) for p in x]
        texts = all(k -> k isa String, ks)
        if dicts
            texts && return Dict{String,Any}(String(k) => v for (k, v) in zip(ks, vals))
            return Dict{Any,Any}(zip(ks, vals))
        end
        isempty(x) && return NamedTuple()
        texts && return NamedTuple{Tuple(Symbol.(ks))}(Tuple(vals))
        return Dict{Any,Any}(zip(ks, vals))
    elseif x isa Tuple
        return map(e -> _finish(e, dicts), x)
    elseif x isa Vector{Any}
        return Any[_finish(e, dicts) for e in x]
    end
    return x
end

# A CSR RESULT's record (MOJOLEARN_RESULT_FORM_CSR: data, indices, indptr, shape; only a "csr" container attribute):
# `Any[data, indices, indptr]`, each as stored, 0-based, in the one order of every sparse answer (lane w907a; it was indptr
# first here alone). No sparse class of the base language takes the shape (plan.py RUNTIME_CARRIED_KEYS "csr_shape"). The
# shape field is not part of it.
_csr_items(f) = f isa NamedTuple ? Any[get(f, :data, nothing), get(f, :indices, nothing), get(f, :indptr, nothing)] : f

# The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the core's words).
# Once per mojolearn_verify call that names a test.
function _verify_lane(test::AbstractString)
    lane = Ref{Int64}(0)
    _check("verify_find", ccall(_fp_verify_find[], Int64, (Cstring, Ptr{Int64}), String(test), lane))
    return lane[]
end

# ABI 12 (lane CORE-VERIFY): THE CORE VERIFY. mojolearn_verify_run over lane `lane` (MOJOLEARN_VERIFY_ALL = -1: every lane, `flags`)
# or, with `coverage`, mojolearn_verify_coverage (the core holds its process-wide lock for the whole run); the RESULT's
# `fields` (the manifest's names, passed by the generated `verify()`) read once each into a Dict, the RESULT freed. The
# core compares and hashes; this reads.
# `lane`: the generated mojolearn_verify's (the manifest's verify_all, or the lane `_verify_lane` answered).
function _verify_columns(coverage::Bool, flags::Int64, fields, lane::Int64 = Int64(-1))
    r = Ref{Int64}(0)
    if coverage
        _check("verify_coverage", ccall(_fp_verify_coverage[], Int64, (Ptr{Int64},), r))
    else
        _check("verify_run", ccall(_fp_verify_run[], Int64, (Int64, Int64, Ptr{Int64}), lane, flags, r))
    end
    try
        # (lane fields-form: the RESULT's one read; each listed column of rank 0 / 1 copied from it, no call)
        rd = _result_read(r[])
        return Dict{String,Any}(String(n) => _read_field(rd, String(n)) for n in fields)
    finally
        ccall(_fp_result_free[], Int64, (Int64,), r[])
    end
end

# (Deleted, lane fields-form: `_result_names`, the public names by a count call and two name calls each; they are
# `_public_names` of the RESULT's one read, `_result_read`.)

# (lane behind-c-b, E4: `_result_present`, the probe of the RESULT's "@present" field, deleted: `_function_call` reads
# the field from the names it already holds, only when the core wrote it; one C call fewer for a call that kept a RESULT)

# Values the core packs back to back, each NUL-ended (a TEXT field, attribute or item), as Strings (`buf` is taken). A
# missing text (the lone byte `_TEXT_NA`: an encoder's missing category) is `missing`: one search for its byte per answer.
function _split_texts(buf::Vector{UInt8})
    holds_missing = findfirst(==(_TEXT_NA), buf) !== nothing
    texts = String[String(t) for t in split(String(buf), '\0'; keepempty = true)][1:end-1]
    return holds_missing ? Union{Missing,String}[codeunits(t) == [_TEXT_NA] ? missing : t for t in texts] : texts
end

# A TEXT field of rank 2 (the labels of several outputs, or one label a step), whose values the core writes row by row,
# as a rows x cols Matrix{String}; any other its Vector. Layout only.
_shaped_texts(texts::Vector{<:Union{Missing,String}}, rank::Integer, rows::Integer, cols::Integer) =
    rank == 2 && length(texts) == rows * cols ? permutedims(reshape(texts, Int(cols), Int(rows))) : texts

# A rank-0 TEXT field (decode's text) as ONE String: its bytes less the one NUL that ends it, a NUL inside kept (the
# first of `_split_texts`' values was cut at it).
_one_text(buf::Vector{UInt8}) = String(isempty(buf) || buf[end] != 0x00 ? buf : buf[1:end-1])

# A field kept in a RESULT, copied once into its Julia array (rank <= 2 column-major; above, row-major memory viewed
# in its own extents). `times` (get_params whole, lane adopt-jl-lean): a DATETIME_NS field answered by
# `times(name, rank, extents)` in Julia's DateTime (`_param_times`), not as Int64 nanoseconds.
function _result_field(result::Int64, name::String; times = nothing)
    rank = Ref{Int64}(0)
    shape = zeros(Int64, _RANK_MAX)
    _check("result_shape", ccall(_fp_result_shape[], Int64, (Int64, Cstring, Ptr{Int64}, Ptr{Int64}), result, name,
                                 rank, shape))
    rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _check("result_get", ccall(_fp_result_get[], Int64,
                               (Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                               result, name, C_NULL, 0, -1, rows, cols, dtype))
    if dtype[] == _DTYPE_TEXT
        # ABI 10 (decision (a)): a TEXT field (get_feature_names_out's names) is *rows NUL-ended values back to back,
        # *cols its BYTE count: copied as stored, split at the NULs into a Vector{String}
        buf = Vector{UInt8}(undef, cols[])
        GC.@preserve buf cols[] > 0 && _check("result_get", ccall(_fp_result_get[], Int64,
                                                                   (Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64},
                                                                    Ptr{Int64}, Ptr{Int64}),
                                                                   result, name, pointer(buf), length(buf), -1, rows,
                                                                   cols, dtype))
        # (adapters3, wire6 W6-3: a TEXT field of rank 0 is ONE String, Sequential.layers' layer name; whole, less its
        # ending NUL)
        return rank[] == 0 ? _one_text(buf) : _shaped_texts(_split_texts(buf), rank[], shape[1], shape[2])
    end
    # (lane W2-GEN feature 10: a C64 / C128 / U8 / U32 / I8 field in its own Julia type; DATETIME_NS as Int64 ns)
    dtype[] == _DTYPE_NONE && return nothing
    (times !== nothing && dtype[] == _DTYPE_DATETIME_NS) && return times(name, Int(rank[]), shape)
    if dtype[] == _DTYPE_ESTIMATOR
        # lane adopt-jl-lean (core-forms B3 / B4 / B1): a HANDLE the caller GAVE (a grid candidate's model, a
        # get_params model): its int64 words copied once, each a `_Given` that `_given` maps to the caller's own model
        n = rank[] == 0 ? 1 : Int(prod(@view shape[1:rank[]]))
        hs = Vector{Int64}(undef, n)
        n > 0 && GC.@preserve hs _check("result_get", ccall(_fp_result_get[], Int64,
                                                            (Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64},
                                                             Ptr{Int64}, Ptr{Int64}),
                                                            result, name, pointer(hs), 8n, -1, rows, cols, dtype))
        return rank[] == 0 ? _Given(hs[1]) : _Given.(hs)
    end
    # thin3-g2 (thin2-core rows 29, 32): a BOOL field (a "bool" text output, a logical column) is Julia's Bool, written by
    # the core into an Array of them (rank 0 a Bool)
    code = dtype[] in _TICK_DTYPES ? _DTYPE_I64 :  # (lane w8-core: ticks as Int64)
           dtype[] in _IO_DTYPES || dtype[] == _DTYPE_DATETIME_NS || dtype[] == _DTYPE_BOOL ? dtype[] : _DTYPE_F64
    r = rank[]
    # (parity-api: *cols MOJOLEARN_COLS_ZERO_WIDTH is a matrix of rows x 0, nothing to copy; cols 0 stays a vector)
    width = cols[] == _COLS_ZERO_WIDTH ? Int64(0) : max(cols[], 1)
    extents = r == 0 ? Int64[] : r <= 2 ? (r == 1 ? Int64[rows[]] : Int64[rows[], width]) : shape[1:r]
    # lane adopt-jl-lean (core-forms B6): a field of rank above 2 of a core real, uint8 or bool is asked COLUMN-MAJOR
    # (MOJOLEARN_LAYOUT_COLUMN_MAJOR: the core writes Julia's own order in its one copy) into a plain Array of its
    # extents; was row-major memory viewed through a PermutedDimsArray. Any other dtype keeps that view.
    cm = r > 2 && (code in _CORE_CODES || code == _DTYPE_U8 || code == _DTYPE_BOOL)
    A, dst_dtype = cm ? (Array{_io_type(code)}(undef, Tuple(Int.(extents))...), code | _LAYOUT_COLUMN_MAJOR) :
                        _function_dst(code, r, extents)
    if length(A) > 0
        GC.@preserve A _check("result_get", ccall(_fp_result_get[], Int64,
                                                  (Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64},
                                                   Ptr{Int64}),
                                                  result, name, pointer(A), length(A) * sizeof(eltype(A)), dst_dtype,
                                                  rows, cols, dtype))
    end
    return cm ? A : _function_value(A, r)
end
