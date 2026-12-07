# SPDX-License-Identifier: Apache-2.0
#
# runtime.jl: THE JULIA ADAPTER'S RUNTIME over libmojolearn_core (capi/mojolearn_core.h, the interface version of the
# manifest it was generated from, ABI 11; lanes A-JULIA, A2-JULIA, A3-JULIA, W2-GEN, 2026-12-06). Mojolearn is beta. The
# only hand-written Julia of the package besides src/Mojolearn.jl and the optional
# SparseArrays extension (ext/MojolearnSparseArraysExt.jl). Nothing here names an
# estimator, a parameter, a default, a choice or an attribute's storage: estimators are made BY NAME from named
# values (mojolearn_estimator_new_with_handles: the core's defaults, checks, refusal texts and stages), fitted and
# called by the operation words the core gives for each method (read once when the package loads), and their
# attributes read BY NAME. The constructors and methods that call this file are generated from
# capi/mojolearn_api.json (tools/ops/adapter_templates/julia_template.py).
#
# THE RUNTIME'S DUTIES (capi/README.md "ADDING A LANGUAGE"):
#   1. load and check: __init__ (src/Mojolearn.jl) opens the two Mojo runtime libraries, then libmojolearn_core,
#      resolves every C entry ONCE into a typed Ref (`_ENTRIES`), and refuses a library of another C API version or
#      estimator schema in words;
#   2. values: a Julia value becomes one named value (`_pack!`), packed once per call;
#   3. arrays in and out AS JULIA HOLDS THEM (`_matrix_arg`, `_vector_arg`): the copy rule is stated there;
#   4. errors: a nonzero return becomes a `MojolearnError` carrying the core's full text and its class word;
#   5. lifetime: the core owns the state; a model holds its handle, freed once by its finalizer or by close(model).
#
# Cost: every public call is one or two core calls (an output's size, then the call) and the allocation of its
# Julia result; the one conversion of each array is the core's (split over the host's cores); nothing here loops
# over the data but the two loops the C library's text form needs: text labels are copied once into one packed buffer
# at a fit or a score (`_text_labels_arg`), and a predict's class indices are mapped through classes_ (`_label_map`:
# an index lookup). The core sorts and encodes every label (capi/mojolearn_core.h "THE LABELS RULE").

using Libdl
import Dates    # a DateTime X / array argument travels as int64 nanoseconds (MOJOLEARN_DTYPE_DATETIME_NS); no name
                # of Dates is brought into the package (a generated name never meets one)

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
const _LAYOUT_COLUMN_MAJOR = Int64(256)
const _LAYOUT_SPARSE = Int64(1024)          # ABI 10: x is a mojolearn_sparse descriptor
const _CLASSES_LABELS = Int64(-1)
# ABI 11 value kinds (capi/mojolearn_core.h MOJOLEARN_VALUE_DATETIMES / _CALLABLE): read here by their header words, so a
# constants file generated before they were in the manifest still packs them
const _VALUE_DATETIMES = Int64(13)
const _VALUE_CALLABLE = Int64(14)
const _LENT_MIN_ELEMENTS = 64              # MOJOLEARN_LENT_MIN_ELEMENTS: the smallest ARRAY the core borrows
# the RESULT fields that carry its warnings (mojolearn_result_notice reads them): never an output of the call
const _NOTICE_FIELDS = ("notices", "notice_categories")
const _OP_FIT = Int64(3)
const _OP_PARTIAL_FIT = Int64(11)
const _BLOCK_BY_INDEX = Int64(1)
const _IMPORT_DONE = Int64(2)
const _CAN_CLASSIFIER = Int64(524288)
const _CAN_NOTICES = Int64(134217728)
const _GIL_FREE = Int64(268435456)
const _OUTPUT_KIND_SCALAR = Int64(0)
const _OUTPUT_KIND_ARRAY = Int64(1)
const _RANK_MAX = 8
const _TEXT_FIRST = 64                      # a text entry's first buffer; a longer text costs one more call
const _DEVICE_GPU = Int64(0)
const _DEVICE_DEFAULT = Int64(2)
const _MODE_FAST = Int64(0)
const _X_STEPS_SHIFT = 16                   # MOJOLEARN_X_STEPS(t): X of rank 3 as n rows of t * f columns
const _SIZE_FIT_OUTPUT = Int64(281474976710656)     # ABI 10: a fit output's ask, sized from this input (decision (e))
const _SPARSE_CSR = Int64(1)
const _SPARSE_CSC = Int64(2)
const _SPARSE_ONE_BASED = Int64(1)
const _ATTR_SHAPE_BY_STATE = -2             # attribute_info's rank of an attribute a setting shapes (ask the state)
const _ATTR_STATE = -3                      # the generated rank of a handle-valued attribute (mojolearn_estimator_result)
const _ATTR_NONE = -4                       # the generated rank of an attribute that is always Python's None
const _VENDORS = (:cpu, :metal, :cuda, :hip)
const _NOTICE_CATEGORIES = (:UserWarning, :RuntimeWarning, :UndefinedMetricWarning)

# ---- the C entries: one typed Ref each, filled ONCE by `_load_library` (Libdl.dlsym); every call goes through its
# pointer (`ccall(_fp_x[], ...)`), never a lookup by name.

const _fp_core_abi_version = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_core_schema_hash = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_core_last_error = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_core_column = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_free = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_capabilities = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_digest = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_fit = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_call = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_outputs = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_export = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_import = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_labels_restore = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_call_named = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_method = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute_info = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute_items = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute_item = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_new_with_handles = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_set_params = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_get_param = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_grid = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_notice = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_find = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_describe = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_output = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_outputs = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_function_call = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_get = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_shape = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_count = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_name = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_result_free = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 10
const _fp_core_version = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_training_digest = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_member_used = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_save = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_load = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_model_format = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_clone = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_attribute_shape = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_result = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_estimator_get_param_items = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 11 (decision (m)): the class of a state the core made (by name, loaded, cloned, minted by a fit)
const _fp_estimator_class = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 11 (THE ONE LIST row 2): the warnings a function's or a method's RESULT carries
const _fp_result_notice = Ref{Ptr{Cvoid}}(C_NULL)
# ABI 12 (lane CORE-VERIFY): the verify inside the core (its report and coverage are RESULT handles)
const _fp_verify_run = Ref{Ptr{Cvoid}}(C_NULL)
const _fp_verify_coverage = Ref{Ptr{Cvoid}}(C_NULL)

const _ENTRIES = (
    :mojolearn_core_abi_version => _fp_core_abi_version,
    :mojolearn_core_schema_hash => _fp_core_schema_hash,
    :mojolearn_core_last_error => _fp_core_last_error,
    :mojolearn_core_column => _fp_core_column,
    :mojolearn_member_free => _fp_member_free,
    :mojolearn_member_capabilities => _fp_member_capabilities,
    :mojolearn_member_digest => _fp_member_digest,
    :mojolearn_member_fit => _fp_member_fit,
    :mojolearn_member_call => _fp_member_call,
    :mojolearn_member_outputs => _fp_member_outputs,
    :mojolearn_member_export => _fp_member_export,
    :mojolearn_member_import => _fp_member_import,
    :mojolearn_member_labels_restore => _fp_member_labels_restore,
    :mojolearn_member_call_named => _fp_member_call_named,
    :mojolearn_estimator_method => _fp_estimator_method,
    :mojolearn_estimator_attribute_info => _fp_estimator_attribute_info,
    :mojolearn_estimator_attribute => _fp_estimator_attribute,
    :mojolearn_estimator_attribute_items => _fp_estimator_attribute_items,
    :mojolearn_estimator_attribute_item => _fp_estimator_attribute_item,
    :mojolearn_estimator_new_with_handles => _fp_estimator_new_with_handles,
    :mojolearn_estimator_set_params => _fp_estimator_set_params,
    :mojolearn_estimator_get_param => _fp_estimator_get_param,
    :mojolearn_estimator_grid => _fp_estimator_grid,
    :mojolearn_estimator_notice => _fp_estimator_notice,
    :mojolearn_function_find => _fp_function_find,
    :mojolearn_function_describe => _fp_function_describe,
    :mojolearn_function_output => _fp_function_output,
    :mojolearn_function_outputs => _fp_function_outputs,
    :mojolearn_function_call => _fp_function_call,
    :mojolearn_result_get => _fp_result_get,
    :mojolearn_result_shape => _fp_result_shape,
    :mojolearn_result_count => _fp_result_count,
    :mojolearn_result_name => _fp_result_name,
    :mojolearn_result_free => _fp_result_free,
    :mojolearn_core_version => _fp_core_version,
    :mojolearn_member_training_digest => _fp_member_training_digest,
    :mojolearn_member_used => _fp_member_used,
    :mojolearn_model_save => _fp_model_save,
    :mojolearn_model_load => _fp_model_load,
    :mojolearn_model_format => _fp_model_format,
    :mojolearn_estimator_clone => _fp_estimator_clone,
    :mojolearn_estimator_attribute_shape => _fp_estimator_attribute_shape,
    :mojolearn_estimator_result => _fp_estimator_result,
    :mojolearn_estimator_get_param_items => _fp_estimator_get_param_items,
    :mojolearn_estimator_class => _fp_estimator_class,
    :mojolearn_result_notice => _fp_result_notice,
    :mojolearn_verify_run => _fp_verify_run,
    :mojolearn_verify_coverage => _fp_verify_coverage,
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
#   - a call that NAMES A STATE of a kind without MOJOLEARN_GIL_FREE (fit, call, outputs, attributes, parameters,
#     digests, used, export / import, model save, clone, result, notices): ONE PROCESS-WIDE LOCK (`_PROCESS_LOCK`, the
#     header's decision (b): the core's registries such a kind touches are process-wide, so a lock per family would not
#     protect them), held once per public call; it also keeps one state to one thread at a time. The core's device lock
#     (one per GPU device, inside the core's entries) protects a device's context only, so this lock stays;
#   - mojolearn_model_load: a construction that runs the member's NEW and IMPORT; the kind is known only after it, so it
#     takes the process-wide lock (a kind without MOJOLEARN_GIL_FREE needs it; once per load);
#   - ONE STATE FROM ONE THREAD AT A TIME (the header: "the caller's to prevent (a mutex per state handle in the
#     adapter)"): a call that names the state of a GIL_FREE kind holds the model's own lock (`state_lock`), once per
#     public call, so two tasks on one model wait for each other and different models run at once; close(model) takes
#     the same lock as a call (it waits for a call in flight); a finalizer takes none (it runs on an unreachable model);
#   - FUNCTIONS (mojolearn_function_call / _outputs): the same process-wide lock unless the function's describe flags
#     carry MOJOLEARN_GIL_FREE;
#   - RESULT reads and frees: any thread (a result is read and freed by the call that made it);
#   - LEFT TO THE CALLER (documented): a nested model is not freed or fitted by another task while a construction reads
#     it (the header's words for a nested handle).
const _PROCESS_LOCK = ReentrantLock()
# Set by an atexit hook (__init__): Julia runs its atexit hooks, then every pending finalizer, then the C exit (the
# libraries' own teardown). A finalizer at exit frees nothing: the process ends and takes the core's table with it, and
# no C call is made into a runtime that may be shutting down.
const _EXITING = Ref(false)

const _LIB_NAME = r"^mojolearn_core(_(metal|sm_[0-9]+|gfx[0-9]+)_(identical|fast))?$"

function _load_error(why::AbstractString)
    error("Mojolearn: $why. Set MOJOLEARN_LIB_DIR (the directory of libmojolearn_core), MOJOLEARN_RUNTIME_LIB_DIR " *
          "(the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, <repo>/.pixi/envs/default/lib) and, " *
          "for a GPU column or the fast mode, MOJOLEARN_LIB_NAME (mojolearn_core_<target>_<identical|fast>); see the " *
          "package README")
end

# RTLD_NOW | RTLD_LOCAL: the flags the known-good loaders use for the same libraries (R's dyn.load of the package's
# shared object, local = TRUE, now = TRUE, r/mojolearn/src/Makevars.in; CPython's extension import). Not GLOBAL: the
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
function _load_library()
    _LIB[] == C_NULL || return nothing
    libdir = get(ENV, "MOJOLEARN_LIB_DIR", "")
    rtdir = get(ENV, "MOJOLEARN_RUNTIME_LIB_DIR", "")
    name = get(ENV, "MOJOLEARN_LIB_NAME", "mojolearn_core")
    isempty(libdir) && _load_error("MOJOLEARN_LIB_DIR is not set")
    isempty(rtdir) && _load_error("MOJOLEARN_RUNTIME_LIB_DIR is not set")
    occursin(_LIB_NAME, name) || _load_error("MOJOLEARN_LIB_NAME '$name' is not a core library name " *
                                             "(mojolearn_core, or mojolearn_core_<target>_<identical|fast>)")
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
`:TypeError`, `:AttributeError`, `:NotImplementedError`, ...), `text` the core's full text, which `showerror` prints.
"""
struct MojolearnError <: Exception
    kind::Symbol
    text::String
end
MojolearnError(text::AbstractString) = MojolearnError(_error_kind(text), String(text))
Base.showerror(io::IO, e::MojolearnError) = print(io, e.text)

function _error_kind(text::AbstractString)
    m = match(r"^([A-Za-z_][A-Za-z0-9_]*): ", text)
    return m === nothing ? :Error : Symbol(m.captures[1])
end

# The calling thread's refusal text (the C library keeps it per thread). Called right after the failing call, in the
# same task with no yield in between, so on the same thread. Finalizers are held off on this task while it is read:
# the buffer's allocation may collect, and a finalizer's mojolearn_member_free on this thread between the size and
# the copy would replace the text if it were refused (the failure path only; a success pays nothing).
function _core_text(what::AbstractString, rc::Int64)
    GC.enable_finalizers(false)
    try
        len = ccall(_fp_core_last_error[], Int64, (Ptr{UInt8}, Int64), C_NULL, 0)
        len <= 0 && return "mojolearn core: $what failed (code $rc) with no error text"
        buf = Vector{UInt8}(undef, len + 1)
        ccall(_fp_core_last_error[], Int64, (Ptr{UInt8}, Int64), buf, len + 1)
        return String(resize!(buf, len))
    finally
        GC.enable_finalizers(true)
    end
end

@inline _check(what::AbstractString, rc::Int64) = rc == 0 ? nothing : throw(MojolearnError(_core_text(what, rc)))

# ---- Python's None, and "not given"
#
# THE RULE (one sentence, the user's): `nothing` is Python's None, and a keyword you do not pass keeps the core's
# default. So `KMeans(random_state = nothing)` sends None (the core refuses it in its words where the parameter takes
# no None), and `KMeans()` sends nothing for random_state. `_UNSET` is the generated keywords' internal default only:
# never a user's value, never sent.
struct _Unset end
const _UNSET = _Unset()
Base.show(io::IO, ::_Unset) = print(io, "(not given)")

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
    label_dtype::Int64                          # MOJOLEARN_DTYPE_* of the labels the core encoded (TEXT too), else -1
    y_matrix::Bool                              # the fit's y was a matrix (one column per target)
    fitted::Bool
    text_classes::Union{Nothing,Vector{String}} # classes_ of a fit on text labels, read once after the fit
    state_lock::ReentrantLock                   # one task on the state at a time, for a GIL_FREE kind ("THREADS")
    # a ParameterGrid / ParameterSampler's grid entries in the order they were handed to the core (`_grids!`): the core
    # answers a candidate as the POSITION of its value in each entry's list, the values stay with the caller
    grid::Union{Nothing,Vector{Pair{String,Vector{Any}}}}
    # ABI 11 (decision (q), MOJOLEARN_VALUE_LENT): the buffers an ARRAY / INTEGERS value of the construction or of
    # set_params! was LENT from (the caller's Vector itself, or the one row-major copy of a Matrix), by parameter name:
    # held beside the handle while the state may read them (replaced by set_params!; dropped with the model)
    lent::Dict{String,Any}
    # lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the construction keeps (an optimizer's params: the caller's
    # own Float32 arrays, written in place by the core), passed as every "held" array of a later call (`_call_rich`)
    held::Vector{Any}
end

# A model around a state handle the core just made (construction, clone, load, a handle-valued attribute): freed once
# from here on, whatever follows; its kind's capability mask read once.
function _model(::Type{Estimator{N}}, handle::Int64, family::Int64, params::Vector{Pair{Symbol,Any}}) where {N}
    m = Estimator{N}(handle, family, Int64(0), _SESSION[], params, Int64(-1), false, false, nothing, ReentrantLock(),
                     nothing, Dict{String,Any}(), Any[])
    finalizer(_finalize, m)
    _read_mask!(m)
    return m
end

# Every model is one value in a broadcast (`predict.(Ref(m), Xs)` is not needed: `predict.(m, Xs)` works), also a model
# that iterates (a ParameterGrid).
Base.broadcastable(m::AbstractEstimator) = Ref(m)

const _FIELDS = fieldnames(Estimator{:x})

@inline function Base.getproperty(m::Estimator, s::Symbol)
    s in _FIELDS && return getfield(m, s)
    return attribute(m, s)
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
_param_types(::Type) = _NO_TYPES
_lent_params(::Type) = ()   # lane adapt2: the construction params the manifest marks "lent" (any size)
# lane adapt2 (offer.attribute_answer): name => (:class_value, text) | (:param,) | (:dict_keys, keys) |
# (:none_sentinel, sentinel)
_answers(::Type) = Dict{String,Tuple}()
_readings(::Type) = _NO_TYPES
_param_names(::Type) = ()
_attributes(::Type) = Dict{String,Tuple{Int64,Int64}}()
_attribute_names(::Type) = ()
_methods(::Type) = ()
# lane W2-GEN: the names of an estimator's attributes and method outputs that are 0-based positions, and of its
# parameters that are (`_from0` / `_to0`: Julia counts from 1); its "compose" attributes; whether the core keeps a
# model file of it (the manifest's "model_file"; an estimator without the mark: yes, as before)
_positions(::Type) = ()
_position_params(::Type) = ()
const _NO_COMPOSES = Dict{String,Tuple{Vector{Pair{Symbol,String}},Vector{Pair{Symbol,String}}}}()
_composes(::Type) = _NO_COMPOSES
_model_file(::Type) = true
# lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): the attributes that are the model itself ("self"), that
# hold a text ("text": name => form) or a list of byte strings ("ragged_lengths")
_selves(::Type) = ()
const _NO_TEXTS = Dict{String,String}()
_texts(::Type) = _NO_TEXTS
_raggeds(::Type) = ()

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

_estimator_name(::Estimator{N}) where {N} = String(N)
@inline _gil_free(m::Estimator) = (m.mask & _GIL_FREE) != 0

@inline function _locked(f, lk::ReentrantLock)
    lock(lk)
    try
        return f()
    finally
        unlock(lk)
    end
end

# A call that names the model's state: under the one process-wide lock, or, for a MOJOLEARN_GIL_FREE kind, under the
# model's own lock (one state from one thread at a time; "THREADS").
@inline _serially(f, m::Estimator) = _locked(f, _gil_free(m) ? getfield(m, :state_lock) : _PROCESS_LOCK)

# The live handle of a model, or a refusal in words.
function _live(m::Estimator)
    h = m.handle
    if h == 0
        throw(MojolearnError(:ValueError, "ValueError: this $(_estimator_name(m)) was closed (close(model)): make it " *
                                          "again"))
    elseif m.session != _SESSION[]
        throw(MojolearnError(:ValueError, "ValueError: this $(_estimator_name(m)) was made in another process: its " *
                                          "native state lives in the process that made it; use save_state / " *
                                          "restore_state, or make it again"))
    end
    return h
end

# FREE once, with no lock: the header lets a free run on any thread at once (the core's state table locks itself), so
# a finalizer frees at once, wherever it runs. `explicit`: close(); a finalizer at process exit frees nothing.
function _free!(m::Estimator, explicit::Bool)
    h = m.handle
    (h == 0 || m.session != _SESSION[] || (!explicit && _EXITING[])) && return nothing
    m.handle = 0
    ccall(_fp_member_free[], Int64, (Int64, Int64), m.family, h)
    return nothing
end
_finalize(m::Estimator) = _free!(m, false)

"""
    close(model)

Free the model's native state now (the garbage collector frees it otherwise). Safe to call twice; a closed model
refuses every later call. A call of the model in flight on another task finishes first.
"""
Base.close(m::Estimator) = _serially(() -> _free!(m, true), m)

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
end
_Named() = _Named(String[], Int64[], Float64[], Int64[], Any[], Any[], Union{Nothing,Vector{Int64}}[],
                  AbstractEstimator[])

function _push!(v::_Named, key::String, kind::Integer; number::Float64 = 0.0, integer::Int64 = Int64(0),
                text::Union{Nothing,String,Vector{UInt8}} = nothing,
                tuple::Union{Nothing,Vector{Float64},Vector{Int64}} = nothing,
                handles::Union{Nothing,Vector{Int64}} = nothing)
    occursin('\0', key) && throw(ArgumentError("a parameter name holds a NUL character"))
    # every text travels as a NUL-terminated C string (a TEXT value, a dict's or an estimator list's joined names): a
    # NUL inside would cut it short without a word (a TEXTS value is checked where it is packed: `_texts_buffer`)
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
# the parameter takes them. It counts as models only when at least one element IS a model.
function _estimator_list(x)
    # a container of numbers is never one (no scan of a numeric array parameter)
    (x isa AbstractVector || x isa Tuple) && !isempty(x) && !(eltype(x) <: Real) || return nothing
    named = all(e -> e isa Pair && first(e) isa _TextLike, x)
    items = named ? [last(e) for e in x] : collect(x)
    any(e -> e isa AbstractEstimator, items) || return nothing
    all(e -> e isa AbstractEstimator || _is_word(e), items) || return nothing
    return items, named ? join((String(first(e)) for e in x), '\x1f') : nothing
end

"""The core's named value of one Julia value (a construction, a fit's or a method's keyword, a function's value).
`vtype`: the parameter's manifest value type where it matters (array / tuple / list / dict), else ""."""
function _pack!(v::_Named, key::String, x, vtype::AbstractString)
    if x === nothing
        _push!(v, key, _VALUE.None)
    elseif x isa AbstractVector && !isempty(x) && all(e -> e isa Tuple, x)
        # lane adapt2 (nn1b W4, offer.tuple_texts): a list of tuples, each one text of its fields joined by "\x1f"
        _pack!(v, key, tuple_texts(x), vtype)
    elseif x isa Bool
        _push!(v, key, _VALUE.bool; number = x ? 1.0 : 0.0, integer = Int64(x))
    elseif x isa Integer && !(typemin(Int64) <= x <= typemax(Int64))
        # lane adapt2 (nn2b2 W2, "lent_text"): an integer beyond Int64 as its decimal text (the core reads the digits
        # where the parameter takes them, and refuses it in the parameter's words elsewhere)
        _pack!(v, key, string(x), vtype)
    elseif x isa Integer
        i = try
            Int64(x)
        catch
            throw(ArgumentError("$key = $x is outside Int64"))
        end
        _push!(v, key, _VALUE.int; number = Float64(i), integer = i)    # exact: the core reads `integers`
    elseif x isa Real
        _push!(v, key, _VALUE.float; number = Float64(x))
    elseif x isa _TextLike
        _push!(v, key, _VALUE.str; text = String(x))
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
        _push!(v, key, _VALUE.estimator_list; integer = Int64(length(items)), text = names, handles = handles)
    elseif x isa Tuple && all(e -> e isa Real, x)
        # a Python tuple of numbers (MinMaxScaler's feature_range)
        t = Float64[Float64(e) for e in x]
        _push!(v, key, _VALUE.tuple; integer = Int64(length(t)), tuple = t)
    elseif x isa AbstractArray{<:Dates.DateTime} && ndims(x) <= 2
        # ABI 11 (decision (s)): DATETIMES, int64 nanoseconds since 1970 laid out as INTEGERS (ProphetForecaster's
        # changepoints): converted once, row-major for a matrix; the core refuses it in the parameter's words elsewhere
        r, c = x isa AbstractMatrix ? size(x) : (length(x), 0)
        t = Vector{Int64}(undef, length(x))
        if x isa AbstractMatrix
            for i in 1:r, j in 1:c
                t[(i - 1) * c + j] = _ns(x[i, j])
            end
        else
            for (i, e) in enumerate(x)
                t[i] = _ns(e)
            end
        end
        _push!(v, key, _VALUE_DATETIMES; number = Float64(c), integer = Int64(length(t)), tuple = t)
    elseif x isa Function
        # ABI 11 (decision (s)): CALLABLE, passed through with its repr; the core never calls it and refuses it in the
        # parameter's own words, naming the native alternative (no refusal decided here)
        _push!(v, key, _VALUE_CALLABLE; text = replace(repr(x), '\0' => ' '))
    elseif x isa AbstractMatrix{<:Real}
        # an ARRAY: its elements row-major (the C form), its column count; one copy, once per call
        r, c = size(x)
        t = Vector{Float64}(undef, r * c)
        for i in 1:r, j in 1:c
            t[(i - 1) * c + j] = Float64(x[i, j])
        end
        _push!(v, key, _VALUE.array; number = Float64(c), integer = Int64(r * c), tuple = t)
    elseif x isa AbstractVector{<:Integer} && !(eltype(x) <: Bool) &&
           (!("array" in split(vtype, '|')) || "integers" in split(vtype, '|'))
        # ABI 10 (decision (c)): a list of whole numbers travels EXACT, as INTEGERS (naive Bayes classes above 2^53, a
        # GBDT's index lists, partial_fit's classes: the template marks its form "integers|array"); the core keeps their
        # float64 view beside them. Where the parameter takes an array only, a Vector is an ARRAY (below), as before
        # (a Vector{Int64} is passed as it is: lent, never copied; any other is converted once)
        t = x isa Vector{Int64} ? x : Vector{Int64}(x)
        _push!(v, key, _VALUE.integers; number = 0.0, integer = Int64(length(t)), tuple = t)
    elseif x isa AbstractVector{<:Real}
        # a Vector is an array where the parameter takes one, else a list of numbers (a Vector{Float64} as it is)
        t = x isa Vector{Float64} ? x : Vector{Float64}(x)
        kind = "array" in split(vtype, '|') ? _VALUE.array : _VALUE.list
        _push!(v, key, kind; number = 0.0, integer = Int64(length(t)), tuple = t)
    elseif (x isa AbstractVector || x isa Tuple) && !isempty(x) && all(e -> e isa _TextLike, x)
        # ABI 10 (decision (c)): a list of texts, TEXTS (Harmony's reference values, a categories list, partial_fit's
        # text classes): the values back to back, each NUL-ended, in one buffer
        _push!(v, key, _VALUE.texts; integer = Int64(length(x)), text = _texts_buffer(key, x))
    elseif x isa AbstractDict || x isa NamedTuple
        _pack_dict!(v, key, x)
    else
        throw(ArgumentError("$key: a $(typeof(x)) is not a value the core takes (a number, a string or Symbol, " *
                            "true / false, `nothing` for None, a Tuple or Vector of numbers or of strings, a numeric " *
                            "Matrix, a Dict of numbers, a model, or a Vector of models)"))
    end
    return v
end

# The one buffer of a TEXTS value: each item's UTF-8 bytes and a NUL, one after the other (once per value).
function _texts_buffer(key::String, items)
    io = IOBuffer()
    for e in items
        s = String(e)
        occursin('\0', s) && throw(ArgumentError("$key holds a text with a NUL character"))
        write(io, s)
        write(io, 0x00)
    end
    return take!(io)
end

# A DICT (class_weight = Dict(0 => 1.0, 1 => 2.0), or text keys): text keys joined by the unit separator with their
# values; numeric keys: the keys then the values.
function _pack_dict!(v::_Named, key::String, x)
    ks = collect(keys(x))
    vals = collect(values(x))
    all(e -> e isa Real, vals) || throw(ArgumentError("$key: a dict parameter maps keys to numbers"))
    if all(k -> k isa _TextLike, ks)
        _push!(v, key, _VALUE.dict; integer = Int64(length(ks)), text = join((String(k) for k in ks), '\x1f'),
               tuple = Float64[Float64(e) for e in vals])
    elseif all(k -> k isa Real, ks)
        _push!(v, key, _VALUE.dict; integer = Int64(length(ks)),
               tuple = vcat(Float64[Float64(k) for k in ks], Float64[Float64(e) for e in vals]))
    else
        throw(ArgumentError("$key: a dict parameter's keys are all strings or all numbers"))
    end
    return v
end

# Calls f(n, keys, kinds, numbers, integers, texts, tuples, handles) with the C arrays of `v`, every buffer they
# point into kept alive for the call.
function _with_named(f, v::_Named)
    n = length(v.keys)
    keys = Vector{Ptr{UInt8}}(undef, n)
    texts = Vector{Ptr{UInt8}}(undef, n)
    tuples = Vector{Ptr{Float64}}(undef, n)
    handles = Vector{Ptr{Int64}}(undef, n)
    vk, vt, vu, vh, vn = v.keys, v.texts, v.tuples, v.handles, v.nested
    GC.@preserve vk vt vu vh vn begin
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

# The named values of keywords: a value not given (`_UNSET`) is not sent; `nothing` is sent as None. `positions`: the
# names whose values are positions (counted from 1 here, from 0 by the core: `_to0`).
function _keywords(kwargs, types::Dict{String,String}, positions = ())
    v = _Named()
    for (k, x) in pairs(kwargs)
        x isa _Unset && continue
        key = String(k)
        _pack!(v, key, key in positions ? _to0(x) : x, get(types, key, ""))
    end
    return v
end

# LENT VALUES (ABI 11, decision (q); capi/mojolearn_core.h MOJOLEARN_VALUE_LENT): every ARRAY value of at least 64
# elements of a construction or of set_params! is lent for the state's life: its kind carries the flag (the manifest's
# value_flags.lent; 0 for a manifest without it: nothing changes) and the buffer it points into is returned, by name,
# for the model to hold (`Estimator.lent`). A Vector{Float64} / Vector{Int64} the caller gave is that buffer (no copy);
# any other array was converted once by `_pack!` and the model holds the copy. Do not modify an array a model was given.
function _lend!(v::_Named, always = ())
    held = Dict{String,Any}()
    _VALUE_LENT == 0 && return held
    for i in eachindex(v.kinds)
        # lane LENT's rule (wiring-contracts.md "## LENT" (1)): the core borrows only an ARRAY of >= 64 float64 elements,
        # contiguous row-major: `_pack!` hands exactly that (the caller's Vector{Float64} itself, else the one row-major
        # Float64 copy of a Matrix, a view or another eltype), which the model keeps. A smaller ARRAY, and INTEGERS /
        # DATETIMES (the flag would mean a copy there), go unflagged: the core copies them once, nothing is held
        # (lane adapt2, wire-gen2 A10.4: a param in `always`, the manifest's "lent", is lent at ANY size)
        if v.kinds[i] == _VALUE.array && (length(v.tuples[i]) >= _LENT_MIN_ELEMENTS ||
                                          (v.keys[i] in always && !isempty(v.tuples[i])))
            v.kinds[i] |= _VALUE_LENT
            held[v.keys[i]] = v.tuples[i]
        end
    end
    return held
end

# ---- POSITIONS (orchestrator decision, audit-a3-r SHARED NEED 3; lane W2-GEN feature 4): row / column / node positions
# count from 0 in the core and from 1 in Julia. Every value the manifest marks "positions" converts once at the boundary:
# out +1 (a negative "none" word: `nothing` for one number, 0 inside an array, as Julia's index idiom), in -1 (0 or
# `nothing` given: the core's none). A Bool (a mask) is not a position and is passed as it is.
_from0(x::Bool) = x
_from0(x::Real) = x < 0 ? nothing : x + one(x)
function _from0(A::AbstractArray{T}) where {T<:Real}
    T === Bool && return A
    @inbounds for i in eachindex(A)
        a = A[i]
        A[i] = a < zero(T) ? zero(T) : a + one(T)        # the array is the call's own: converted in place
    end
    return A
end
_from0(xs::AbstractVector{Any}) = Any[_from0(x) for x in xs]   # a list attribute's items
_from0(x) = x
_to0(x::Bool) = x
_to0(x::Integer) = x - 1
_to0(A::AbstractArray{Bool}) = A
_to0(A::AbstractArray{<:Integer}) = A .- 1
_to0(x) = x

# ---- construction

# A new state of estimator N from the given values (keywords not given are not sent: the core's defaults hold;
# `nothing` is None; `extra`: names the constructor has no keyword for, passed on so the core refuses them in
# Python's words).
function _construct(::Type{Estimator{N}}, given::NamedTuple, extra; entry::Union{Nothing,String} = nothing,
                    entry_types::Union{Nothing,Dict{String,String}} = nothing) where {N}
    # lane wire-gen (C56): a NAMED CONSTRUCTOR makes a state of N by the entry's name ("BpeTokenizer.from_ranks_file"),
    # its values read with the entry's types
    name = entry === nothing ? String(N) : entry
    types = entry_types === nothing ? _param_types(Estimator{N}) : entry_types
    readings = _readings(Estimator{N})
    positions = _position_params(Estimator{N})
    v = _Named()
    params = Pair{Symbol,Any}[]
    grids = Pair{String,Any}[]
    for (k, x) in pairs(given)
        x isa _Unset && continue
        push!(params, k => x)
        key = String(k)
        if get(readings, key, "") == "param_grid"
            push!(grids, key => x)          # handed to the core entry by entry after the construction
        else
            # (a position parameter is given from 1: `_to0`; the model keeps the value as given)
            _pack!(v, key, key in positions ? _to0(x) : x, get(types, key, ""))
        end
    end
    for (k, x) in pairs(extra)
        push!(params, Symbol(k) => x)
        _pack!(v, String(k), x, "")
    end
    lent = _lend!(v, _lent_params(Estimator{N}))
    family = Ref{Int64}(-1)
    state = Ref{Int64}(0)
    # a construction takes no lock ("THREADS": the state table locks itself); a nested model passed here is read during
    # the call, so it is not used by another task meanwhile (the caller's, as the header says)
    _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
        rc = ccall(_fp_estimator_new_with_handles[], Int64,
                   (Cstring, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                    Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Ptr{Int64}, Ptr{Int64}),
                   name, n, keys, kinds, numbers, integers, texts, tuples, handles, family, state)
        _check("estimator_new", rc)
    end
    m = _model(Estimator{N}, state[], family[], params)    # from here the state is freed once, whatever follows
    merge!(m.lent, lent)                                    # the lent buffers live as long as the model
    isempty(grids) || _grids!(m, grids)
    return m
end

# lane wire-gen (ABI 13): a constructor that loads named arrays (the manifest's "construct_with": a block's weights):
# the state is made, then the method's slot is called with `arrays` (a Dict / NamedTuple of arrays by name) as its array
# block; a refusal of that call frees the state at once.
function _construct_with(m::Estimator, s::_Method, arrays)
    try
        _call_rich(m, s, (arrays,), NamedTuple())
    catch
        close(m)
        rethrow()
    end
    return m
end

# lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the model keeps (`params`, the caller's own arrays: one array, or
# a Vector of them), handed once to the hidden delivering method `s` (its other values nothing) right after the
# construction; a refusal there frees the state.
function _bind_held(m::Estimator, s::_Method, params, npos::Int = 0)
    arrays = params isa AbstractVector && !(eltype(params) <: Real) ? collect(Any, params) : Any[params]
    setfield!(m, :held, arrays)
    try
        # (its positional values before the variadic arrays given as nothing: Python's bind_params(None, *params))
        _call_rich(m, s, (ntuple(_ -> nothing, npos)..., arrays...), NamedTuple())
    catch
        close(m)
        rethrow()
    end
    return m
end

# lane adapt2 (lm2b GEN 3, offer.dict_delivered): a construction value whose DICT form (named arrays) goes to the
# delivering method's named array block once; any other value was sent at the construction as it is.
function _deliver_named(m::Estimator, s::_Method, value)
    (value isa AbstractDict || value isa NamedTuple) || return m
    return _construct_with(m, s, value)
end

# lane adapt2 (nn1b W4, offer.tuple_texts): a list of tuples as ONE TEXTS value, each tuple's fields joined by "\x1f"
# (an Integer in decimal).
tuple_texts(tuples) = String[join((string(f) for f in t), '\x1f') for t in tuples]

# lane adapt2 (lack-b3 W-DICT, attribute "dict_keys"): the float64 values read, by the manifest's keys in order.
function _dict_attribute(values, keys::Vector{String})
    v = values === nothing ? Float64[] : vec(values)
    return Dict{String,Float64}(keys[i] => Float64(v[i]) for i in 1:min(length(keys), length(v)))
end

# lane adapt2 (lack-b2 W9, attribute "none_sentinel"): an Int read whose sentinel entries are `nothing`; empty: nothing.
function _sentinel_attribute(values, sentinel::Int64)
    (values === nothing || isempty(values)) && return nothing
    any(==(sentinel), values) || return values
    return Union{Nothing,Int64}[v == sentinel ? nothing : Int64(v) for v in vec(values)]
end

# lane adapt2 (misc-b2 W-DIGEST, offer.filled_from): THE ONE ENCODER of this adapter (core/runtime_digest_value.mojo's
# grammar, offer.DIGEST_STRUCTURE): a numeric array of Float32 / Float64 / Int32 / Int64 is the value itself (whole);
# any other value its structure text and the arrays inside it. Reads the value's structure only.
struct DigestRecord
    class::String
    fields::Vector{Pair{String,Any}}
end

function _digest_parts(value)
    if value isa AbstractArray{<:Union{Float32,Float64,Int32,Int64}}
        return (value, nothing, Any[])
    end
    io = IOBuffer()
    items = Any[]
    hexs(raw) = (print(io, bytes2hex(raw)); print(io, ';'))
    function node(v)
        if v === nothing
            print(io, 'N')
        elseif v isa Bool
            print(io, v ? 'T' : 'F')
        elseif v isa Integer
            print(io, 'i', string(v), ';')
        elseif v isa AbstractFloat
            print(io, 'f', string(reinterpret(UInt64, Float64(v)); base = 16, pad = 16))
        elseif v isa AbstractString || v isa Symbol
            print(io, 's'); hexs(codeunits(String(v)))
        elseif v isa AbstractVector{UInt8}
            print(io, 'b'); hexs(v)
        elseif v isa AbstractArray{Bool}
            # W-LO1 (genfix round 8): a Bool array / BitArray is `B<k>;`, lent as UInt8 bytes 0 / 1 (C order: the
            # permuted copy a column-major array needs is the items' own conversion, as for every other item)
            print(io, 'B', length(items), ';')
            push!(items, UInt8.(v))
        elseif v isa AbstractArray{<:Number}
            print(io, 'a', length(items), ';')
            push!(items, v)
        elseif v isa Tuple || v isa AbstractVector
            print(io, 'l', length(v), ';')
            foreach(node, v)
        elseif v isa AbstractDict || v isa NamedTuple
            print(io, 'd', length(v), ';')
            for (k, x) in pairs(v)
                node(k isa Symbol ? String(k) : k)
                node(x)
            end
        elseif v isa DigestRecord
            print(io, 'd', length(v.fields) + 1, ';')
            node("__class__"); node(v.class)
            for (k, x) in v.fields
                node(k); node(x)
            end
        else
            print(io, 'o'); hexs(codeunits(string(nameof(typeof(v)))))
        end
    end
    node(value)
    return (nothing, String(take!(io)), items)
end

# lane wire-gen (ABI 13): a constructor taking its data under another name than "data" (the manifest's
# "construct_input": BatchFeed(batches; ...)): the fit's array block under that name (a Vector of arrays: one per item),
# the fitted model returned.
function _construct_input(m::Estimator, name::String, data)
    items = data isa AbstractVector && !(eltype(data) <: Real) ? collect(data) : Any[data]
    akeys = String[name for _ in items]
    built = [_function_array(a, name) for a in items]
    adata = Any[b[1] for b in built]
    aranks = Int64[b[2] for b in built]
    ashapes = Vector{Int64}[b[3] for b in built]
    adtypes = Int64[b[4] for b in built]
    h = _live(m)
    _serially(m) do
        GC.@preserve akeys adata ashapes begin
            kp = Ptr{UInt8}[pointer(k) for k in akeys]
            dp = Ptr{Cvoid}[_data_ptr(d) for d in adata]
            sp = Ptr{Int64}[pointer(sh) for sh in ashapes]
            GC.@preserve kp dp sp aranks adtypes begin
                rc = ccall(_fp_member_call_named[], Int64,
                           (Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64,
                            Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64},
                            Ptr{Int64}, Ptr{Ptr{UInt8}}, Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64,
                            Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64,
                            Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64, Ptr{Float64},
                            Ptr{Int64}),
                           m.family, h, _OP_FIT, C_NULL, 0, 0, _DTYPE_F32, C_NULL, 0, 0, _DTYPE_F32, C_NULL, 0,
                           _DTYPE_F64, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL,
                           Int64(length(akeys)), kp, dp, aranks, sp, adtypes, 0, C_NULL, C_NULL, C_NULL, C_NULL,
                           Int64(0), C_NULL, C_NULL)
                _check("call_named", rc)
            end
        end
    end
    m.fitted = true
    return m
end

# The kind's capability mask names the state and is not a schema read, and the kind's GIL_FREE bit is what is being
# read: under the process-wide lock (once per construction, clone, load and set_params!).
function _read_mask!(m::Estimator)
    mask = Ref{Int64}(0)
    _locked(_PROCESS_LOCK) do
        rc = ccall(_fp_member_capabilities[], Int64, (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                   m.family, m.handle, mask, C_NULL, C_NULL)
        _check("member_capabilities", rc)
    end
    m.mask = mask[]
    return m
end

# A search's param_grid / param_distributions (one Dict of candidate vectors, or a Vector of them): each (dict, key)
# entry to the core (mojolearn_estimator_grid), which checks the candidates against the nested estimator's parameter in
# its words. The candidates' value forms are the nested estimator's.
function _grids!(m::Estimator, grids)
    nested = findfirst(p -> last(p) isa AbstractEstimator, m.params)
    types = nested === nothing ? _NO_TYPES : _param_types(typeof(last(m.params[nested])))
    entries = Pair{String,Vector{Any}}[]
    for (key, g) in grids
        dicts = g isa AbstractDict ? (g,) : g
        for (d, dict) in enumerate(dicts)
            dict isa AbstractDict || throw(ArgumentError("$key: a grid is a Dict of candidate vectors, or a Vector of them"))
            for (k, candidates) in pairs(dict)
                ks = String(k)
                (candidates isa AbstractString || !(candidates isa Union{AbstractVector,Tuple})) &&
                    throw(ArgumentError("$key: the candidates of $ks are a Vector or a Tuple"))
                push!(entries, ks => Any[candidates...])     # the order the core numbers the entries in
                v = _Named()
                for c in candidates
                    _pack!(v, ks, c, get(types, ks, ""))
                end
                _serially(m) do
                    _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
                        rc = ccall(_fp_estimator_grid[], Int64,
                                   (Int64, Int64, Cstring, Int64, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                                    Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}),
                                   m.handle, Int64(d - 1), ks, n, kinds, numbers, integers, texts, tuples, handles)
                        _check("estimator_grid", rc)
                    end
                end
            end
        end
    end
    m.grid = entries
    return m
end

# A grid candidate as the core answers it (`choices`: the position of its value in each entry's list, -1 for an entry of
# another dict) turned back into the caller's values: a Dict of parameter name => value (an index lookup, as a text
# label is; the values never went to the core).
function _grid_candidate(m::Estimator, choices::AbstractVector{<:Integer})
    entries = m.grid
    entries === nothing && throw(ArgumentError("$(_estimator_name(m)) holds no parameter grid"))
    out = Dict{String,Any}()
    for (e, pos) in enumerate(choices)
        pos >= 0 && (out[first(entries[e])] = last(entries[e])[pos + 1])
    end
    return out
end

# ---- arrays (THE COPY RULE)
#
# X (and a function's matrix) is passed BY POINTER, never copied here, when it is an AbstractMatrix of Float32,
# Float64, Int32 or Int64 whose memory is dense: column-major (a Matrix, a unit-stride view of whole columns) with
# MOJOLEARN_LAYOUT_COLUMN_MAJOR, or row-major (a PermutedDimsArray(M, (2, 1)), a transpose of a Matrix) as it is. The
# core casts it once into the float32 rows its members read (capi/mojolearn_core.h "FLOAT64, INTEGER AND
# COLUMN-MAJOR X"). ANY OTHER X is copied ONCE here into a Matrix: of its own eltype when that is one of the four,
# else of Float64 (Bool, Float16, Int8, ..., a strided view with gaps, a sparse or lazy matrix). A vector (y, sample
# weights, numeric labels) is passed by pointer when it is dense (stride 1) and of an accepted eltype, else copied
# once into a Vector (Float64 for targets and weights).

const _CoreReal = Union{Float32,Float64,Int32,Int64}

_code(::Type{Float32}) = _DTYPE_F32
_code(::Type{Float64}) = _DTYPE_F64
_code(::Type{Int32}) = _DTYPE_I32
_code(::Type{Int64}) = _DTYPE_I64

function _type(code::Integer)
    code == _DTYPE_F32 && return Float32
    code == _DTYPE_F64 && return Float64
    code == _DTYPE_I32 && return Int32
    code == _DTYPE_I64 && return Int64
    return UInt8
end

# What one array argument hands the core: the Julia object read (the caller's array, or the one copy made here),
# its shape and its dtype word.
struct _Arr
    data::Any
    rows::Int64
    cols::Int64
    dtype::Int64
    copied::Bool
end
const _NO_ARR = _Arr(nothing, 0, 0, _DTYPE_F32, false)

_data_ptr(::Nothing) = C_NULL
_data_ptr(A::Array) = Ptr{Cvoid}(pointer(A))
_data_ptr(A::AbstractArray) = Ptr{Cvoid}(Base.unsafe_convert(Ptr{eltype(A)}, A))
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

function _matrix_arg(X, arg::AbstractString)
    if !(X isa AbstractMatrix)
        X isa AbstractVector && throw(ArgumentError("$arg must be a matrix (rows = samples, columns = features), not " *
                                                    "a vector; for one feature use reshape(x, :, 1)"))
        throw(ArgumentError("$arg must be a matrix of real numbers (rows = samples, columns = features); got " *
                            "$(typeof(X))"))
    end
    rows, cols = size(X)
    T = eltype(X)
    if T <: _CoreReal
        s = _strides(X)
        if s !== nothing
            if (s[1] == 1 || rows <= 1) && (s[2] == rows || cols <= 1)
                return _Arr(X, rows, cols, _code(T) | _LAYOUT_COLUMN_MAJOR, false)
            elseif (s[2] == 1 || cols <= 1) && (s[1] == cols || rows <= 1)
                return _Arr(X, rows, cols, _code(T), false)
            end
        end
    end
    T <: Real || throw(ArgumentError("$arg must hold real numbers; got eltype $T (replace missing values with NaN)"))
    C = T <: _CoreReal ? T : Float64
    return _Arr(Matrix{C}(X), rows, cols, _code(C) | _LAYOUT_COLUMN_MAJOR, true)
end

function _vector_arg(v, arg::AbstractString, accept, ::Type{F}) where {F}
    v isa AbstractVector || throw(ArgumentError("$arg must be a vector"))
    T = eltype(v)
    if T in accept
        s = _strides(v)
        s !== nothing && (s[1] == 1 || length(v) <= 1) && return _Arr(v, length(v), 1, _code(T), false)
        return _Arr(Vector{T}(v), length(v), 1, _code(T), true)
    end
    T <: Real || throw(ArgumentError("$arg must hold real numbers; got eltype $T"))
    return _Arr(Vector{F}(v), length(v), 1, _code(F), true)
end

_weights_arg(w) = _vector_arg(w, "sample_weight", (Float32, Float64), Float64)

# X OF RANK 3 (a sequence model's samples x steps x features; MOJOLEARN_INPUT_X3): the core reads n rows of t * f values,
# the feature fastest (MOJOLEARN_X_STEPS(t) in the call's flags). In Julia's column-major memory that is an Array of size
# (f, t, n): a PermutedDimsArray(A, (3, 2, 1)) over such a dense A of an accepted eltype is passed as it is (its parent);
# any other 3-dimensional X (a plain (n, t, f) Array) is copied ONCE into that layout. Returns the argument and its
# step field for the flags.
function _x3_arg(X)
    X isa AbstractArray{<:Real,3} ||
        throw(ArgumentError("X must be a 3-dimensional array (samples, steps, features); got $(typeof(X))"))
    n, t, f = size(X)
    T = eltype(X) <: _CoreReal ? eltype(X) : Float64
    if X isa PermutedDimsArray && eltype(X) === T && parent(X) isa Array && typeof(X).parameters[3] == (3, 2, 1)
        return _Arr(parent(X), n, t * f, _code(T), false), Int64(t) << _X_STEPS_SHIFT
    end
    return _Arr(permutedims(convert(Array{T}, X), (3, 2, 1)), n, t * f, _code(T), true), Int64(t) << _X_STEPS_SHIFT
end

# A SPARSE X (ABI 10, decision (g); capi/mojolearn_core.h `mojolearn_sparse`): one borrowed descriptor of twelve 8-byte
# words, passed where the dense pointer goes with x_dtype MOJOLEARN_LAYOUT_SPARSE. Julia's standard sparse matrix is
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
end
struct _SparseHold
    ref::Base.RefValue{_Sparse}
    keep::Any                       # the arrays the descriptor points into
end
_data_ptr(h::_SparseHold) = Ptr{Cvoid}(Base.unsafe_convert(Ptr{_Sparse}, h.ref))
# without the extension no X is sparse here: a sparse matrix is an AbstractMatrix, copied once into a dense Matrix
_sparse_descriptor(X) = nothing

# The X argument of a method: nothing (a method without X, or an optional X not given), a rank-3 X where the method takes
# one, a sparse descriptor where the method takes one and X is sparse, else a matrix by the copy rule. Returns the
# argument and the flags' step field (MOJOLEARN_X_STEPS(t), 0 for a matrix).
function _x_arg(X, s)
    X === nothing && return _NO_ARR, Int64(0)
    s.x_dtype === :core || return _given_x_arg(X, s.x_dtype), Int64(0)
    _has(s.inputs, _INPUT.x3) && return _x3_arg(X)
    if _has(s.inputs, _INPUT.sparse)
        hold = _sparse_descriptor(X)
        if hold !== nothing
            d = hold.ref[]
            return _Arr(hold, d.rows, d.cols, _LAYOUT_SPARSE, false), Int64(0)
        end
    end
    return _matrix_arg(X, "X"), Int64(0)
end

# X IN ITS OWN DTYPE (lane W2-GEN, feature 10; the manifest's input dtype "given" / "C64"): "given" passes the caller's
# matrix in ITS dtype (a real one by the copy rule above), a DateTime matrix (or Vector, one column) as int64 nanoseconds
# since the Unix epoch with MOJOLEARN_DTYPE_DATETIME_NS (converted once: an Int64 matrix is never read as nanoseconds);
# "C64" passes a ComplexF32 matrix by pointer, any other complex or real matrix converted once into ComplexF32.
_ns(t::Dates.DateTime) = (Dates.value(t) - Dates.UNIXEPOCH) * Int64(1_000_000)
function _given_x_arg(X, form::Symbol)
    X isa AbstractVector && (X = reshape(X, :, 1))
    if form === :C64
        X isa AbstractMatrix{<:Number} || throw(ArgumentError("X must be a matrix of complex numbers"))
        rows, cols = size(X)
        A = X isa Matrix{ComplexF32} ? X : Matrix{ComplexF32}(X)
        return _Arr(A, rows, cols, _DTYPE_C64 | _LAYOUT_COLUMN_MAJOR, !(X isa Matrix{ComplexF32}))
    end
    if X isa AbstractMatrix{<:Dates.DateTime}
        rows, cols = size(X)
        A = Matrix{Int64}(undef, rows, cols)
        for i in eachindex(A, X)
            A[i] = _ns(X[i])
        end
        return _Arr(A, rows, cols, _DTYPE_DATETIME_NS | _LAYOUT_COLUMN_MAJOR, true)
    end
    return _matrix_arg(X, "X")
end

# A regressor's y: a vector, or a matrix of one column per target (Float32 / Float64; an integer y would be read as
# class codes, so any other eltype is copied once into Float64).
function _target_arg(y)
    if y isa AbstractMatrix
        T = eltype(y)
        a = T <: Union{Float32,Float64} ? _matrix_arg(y, "y") : _matrix_arg(Matrix{Float64}(y), "y")
        return _Arr(a.data, a.rows, a.cols, a.dtype, a.copied || !(T <: Union{Float32,Float64})), true
    end
    return _vector_arg(y, "y", (Float32, Float64), Float64), false
end

# ---- labels: a classifier's y, handed to the core as LABELS (MOJOLEARN_CLASSES_LABELS); the core encodes them (its
# sorted classes are classes_) and takes score's y as labels (capi/mojolearn_core.h "THE LABELS RULE": no adapter
# encodes labels).
#   - NUMBERS: a Float32 / Float64 / Int32 / Int64 vector is passed by pointer; any other real eltype (Int8, UInt16,
#     Bool, Float16, ...) is copied once into Int64 (integers) or Float64. predict writes the labels themselves.
#   - TEXT: strings, Symbols or Chars (any AbstractString, Symbol or AbstractChar element) are copied ONCE into one
#     buffer of NUL-ended UTF-8 values (y_dtype MOJOLEARN_DTYPE_TEXT, rows x 1; `_text_labels_arg`): the C library's
#     one form for text. The core sorts them as Python sorts str (by code point), so classes_ is Python's. predict
#     writes each row's CLASS INDEX (Int32), which `_label_map` turns into the label: classes_[index + 1], classes_
#     read once after the fit (`Estimator.text_classes`). A label holding a NUL character cannot be passed (refused in
#     words). Any other eltype (Missing, a categorical value, a mix) is refused in words: pass `string.(y)`.

const _TextLabel = Union{AbstractString,Symbol,AbstractChar}

function _labels_arg(y)
    y isa AbstractVector || throw(ArgumentError("y must be a vector of labels, one per row"))
    T = eltype(y)
    T <: Real || return _text_labels_arg(y)
    return _vector_arg(y, "y", (Float32, Float64, Int32, Int64), T <: Integer ? Int64 : Float64)
end

# The packed TEXT buffer of `labels` (the one copy the C library's text form needs: each value's UTF-8 bytes and a
# NUL, one after the other). Once per fit, score or restore; `write` copies a String's / Symbol's bytes as they are.
function _text_labels_arg(labels::AbstractVector)
    io = IOBuffer(; sizehint = 8 * length(labels))
    for v in labels
        v isa _TextLabel || throw(ArgumentError("y holds a label of type $(typeof(v)): a classifier takes numbers " *
                                                "(a real eltype) or text (strings, Symbols, Chars); pass string.(y) " *
                                                "for other labels"))
        write(io, v)
        write(io, 0x00)
    end
    buf = take!(io)
    # one NUL per label, else a label held a NUL and the core would read it as two
    count(iszero, buf) == length(labels) ||
        throw(ArgumentError("a text label holds a NUL character: the core takes each label as a NUL-ended string"))
    return _Arr(buf, length(labels), 1, _DTYPE_TEXT, true)
end

# The labels of a fit on text labels: each class index the core wrote (0 .. classes - 1) looked up in classes_ (the
# one label map; an index outside classes_ is a BoundsError, never a wrong label).
function _label_map(classes::Vector{String}, index::AbstractArray{<:Integer})
    out = similar(index, String)
    for i in eachindex(index)
        out[i] = classes[index[i] + 1]
    end
    return out
end

# ---- the method slots (generated, one per offered method; their words read once when the package loads)

mutable struct _Method
    estimator::String
    name::String
    shape::Symbol                   # its rows output's column rule: :one, :d (X's), :t (y's), :k (the core's), :none
    types::Dict{String,String}      # its keywords' value forms
    op::Int64
    fit_output::Int64
    inputs::Int64
    output::Int64
    output_dtype::Int64
    role::Int64
    query::Int64
    refused::Union{Nothing,String}  # the core's words when it did not describe the method
    # lane W2-GEN (generated from the manifest, offer.call_form): :result (every output kept in a RESULT, n_dst 0),
    # :names (op NAMES: the RESULT's TEXT field "names"), :core (the form the core's method answer gives)
    call::Symbol
    outputs::Vector{String}         # the outputs in Python's tuple order (a RESULT's fields reordered so)
    positions::Vector{String}       # the outputs (by name; the method's own name for its one output) that are positions
    position_params::Vector{String} # the keywords that are positions
    result_object::Vector{String}   # Python's result object: these attributes are read and returned after the call
    nested::Bool                    # a RESULT field "a__b" is result.a.b (the manifest's "nested_result")
    x_dtype::Symbol                 # :given (X in its own dtype; a DateTime X as nanoseconds), :C64, or :core
    # a method without X whose y is one value PER SAMPLE (its schema shape "[n,1]": KaplanMeierFitter's durations): a
    # Vector y travels as n x 1, not as the one series of n observations a forecaster's "[s,o]" y is (`_fit_y`)
    y_rows::Bool
    # lane wire-gen (ABI 13): a method of the RICH form (`_call_rich`: C54 array block, C55 outputs, C59 admit), or
    # nothing (every other method keeps its form)
    rich::Any
    # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a sparse X is answered sparse (`_sparse_answer`)
    sparse_out::Bool
    # lane wire-gen2 (lack-a2 W10): a fit's keyword arrays (eval_set, group_id, ...): the rich form used when one of
    # `array_kw` is given (`_fit!`), every other fit keeps its path
    rich_kw::Any
    array_kw::Vector{String}
end
_Method(estimator, name, shape, types; call::Symbol = :core, outputs = String[], positions = String[],
        position_params = String[], result_object = String[], nested::Bool = false, x_dtype::Symbol = :core,
        y_rows::Bool = false, rich = nothing, sparse_out::Bool = false, rich_kw = nothing, array_kw = String[]) =
    _Method(estimator, name, shape, types, 0, 0, 0, 0, -1, 0, -1, "mojolearn: the package is not loaded", call,
            String[o for o in outputs], String[p for p in positions], String[p for p in position_params],
            String[a for a in result_object], nested, x_dtype, y_rows, rich, sparse_out, rich_kw,
            String[a for a in array_kw])

# lane wire-gen2 (C60 "output" "same" / "csr"): a sparse X's answer from the RESULT's fields (data; indices / indptr /
# shape when the core gives them, 0-based CSR of the logical matrix; absent: X's own structure). The SparseArrays
# extension gives it its form; without it no X is sparse, so the fields are returned as they are.
_sparse_answer(X, fields) = fields

# lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): the manifest's view of a rich method. `order` its Python
# positions (an admit method's arrays then its values not keyword-only; any other method its inputs then Python's
# positional keywords), `arrays` (name, dtypes, optional, variadic), `outputs` (name, kind, class of a state, text
# form, conditional), `x_dtype` (:U8 / :I64 / :core), `ragged` (X items laid out back to back, their lengths as y),
# `aliases` (an input's Python name => its schema name).
struct _Rich
    order::Vector{String}
    arrays::Vector{Tuple{String,Vector{String},Bool,Bool}}
    arrays_named::Bool
    outputs::Vector{Tuple{String,Symbol,String,String,Bool}}
    x_dtype::Symbol
    ragged::Bool
    aliases::Dict{String,String}
    # lane adapt2 (nn2b2 W1): the arrays that are the model's held arrays (`m.held`), no argument of the caller's
    held::Vector{String}
end
_Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases) =
    _Rich(order, arrays, arrays_named, outputs, x_dtype, ragged, aliases, String[])

# One array of a C54 block as the core takes it: a Real array narrowed once to Float32 where the method's dtypes take
# float32 and not the array's own type (the core refuses a dtype outside its list), else as `_function_array` passes it.
function _rich_array(a, dtypes::Vector{String}, key::String)
    if a isa AbstractArray{<:Real} && !(eltype(a) <: Bool) && "F32" in dtypes
        own = eltype(a) === Float64 ? "F64" : eltype(a) === Int32 ? "I32" : eltype(a) === Int64 ? "I64" :
              eltype(a) === Float32 ? "F32" : ""
        own in dtypes || (a = Float32.(a))
    end
    return _function_array(a, key)
end

# THE RICH CALL of `s` on `m` (mojolearn_member_call_named with the array block and the dst block): `args` the Julia
# call's positional arguments (Python's positions in order; more go to a *args array list), `kwargs` the keywords.
# Returns one output as itself, several as a NamedTuple in Python's order, the model for "self", nothing for "none".
function _call_rich(m::Estimator, s::_Method, args::Tuple, kwargs, r::_Rich = s.rich::_Rich)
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
    X = pop!(given, "X", nothing)
    y = pop!(given, "y", nothing)
    w = pop!(given, "sample_weight", nothing)
    steps = Int64(0)
    xa, ya = _NO_ARR, _NO_ARR
    if r.ragged && X !== nothing
        # lm1 G4: the items back to back as X (bytes or int64 ids), their lengths as y (int64, d x 1)
        parts = r.x_dtype === :U8 ? Vector{UInt8}[e isa AbstractVector{UInt8} ? Vector{UInt8}(e) :
                                                  Vector{UInt8}(codeunits(String(e))) for e in X] :
                Vector{Int64}[Vector{Int64}(e) for e in X]
        flat = reduce(vcat, parts; init = r.x_dtype === :U8 ? UInt8[] : Int64[])
        xa = _Arr(flat, Int64(1), Int64(length(flat)), r.x_dtype === :U8 ? _DTYPE_U8 : _DTYPE_I64, true)
        lens = Int64[length(p) for p in parts]
        ya = _Arr(lens, Int64(length(lens)), Int64(1), _DTYPE_I64, true)
    elseif r.x_dtype === :U8 && X !== nothing
        bytes = X isa AbstractVector{UInt8} ? Vector{UInt8}(X) : Vector{UInt8}(codeunits(String(X)))
        xa = _Arr(bytes, Int64(1), Int64(length(bytes)), _DTYPE_U8, true)
    elseif r.x_dtype === :I64 && X !== nothing
        ids = Vector{Int64}(X)
        xa = _Arr(ids, Int64(1), Int64(length(ids)), _DTYPE_I64, true)
    elseif X !== nothing
        xa, steps = _x_arg(X, s)
    end
    if y !== nothing && ya === _NO_ARR
        ya = _call_y(s, y)
    end
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    # the array block: the declared arrays in order (an absent optional one is not given), a variadic list last; an
    # "arrays_named" Dict / NamedTuple keeps the caller's names
    akeys, adata, aranks, ashapes, adtypes = String[], Any[], Int64[], Vector{Int64}[], Int64[]
    function push_array!(key::String, a, dtypes)
        data, rank, shape, dtype = _rich_array(a, dtypes, key)
        push!(akeys, key); push!(adata, data); push!(aranks, rank); push!(ashapes, shape); push!(adtypes, dtype)
    end
    for (name, dtypes, optional, variadic) in r.arrays
        if name in r.held
            # lane adapt2 (nn2b2 W1): the construction's held arrays, in the declared place
            for item in getfield(m, :held)
                push_array!(name, item, dtypes)
            end
            continue
        end
        a = pop!(given, name, nothing)
        if variadic
            items = a === nothing ? extra : vcat(collect(Any, a), extra)
            for item in items
                push_array!(name, item, dtypes)
            end
        elseif a !== nothing
            if r.arrays_named && (a isa AbstractDict || a isa NamedTuple)
                for (key, item) in pairs(a)
                    push_array!(String(key), item, dtypes)
                end
            elseif a isa Tuple || (a isa AbstractVector && !isempty(a) && all(e -> e isa Tuple, a))
                # lane wire-gen2 (lack-a2 W10): a tuple keyword (eval_set = (X_val, y_val)) or a vector of them: each
                # array under the repeated key, in order
                for item in (a isa Tuple ? a : Iterators.flatten(a))
                    push_array!(name, item, dtypes)
                end
            else
                push_array!(name, a, dtypes)
            end
        end
    end
    kw = _keywords(given, s.types, s.position_params)
    nout = length(r.outputs)
    words = zeros(Int64, 2 * max(nout, 1))
    dsts = Ptr{Cvoid}[C_NULL for _ in 1:nout]
    dranks = zeros(Int64, nout)
    dtypes = fill(_DTYPE_I64, nout)
    two = Int64[2]
    want = false
    any_dst = false
    flags = (s.query >= 0 ? s.query + 1 : Int64(0)) | steps
    value = Ref{Float64}(0.0)
    result = Ref{Int64}(0)
    notes = nothing
    fields = Dict{String,Any}()
    xd, yd, wd = xa.data, ya.data, wa.data
    _serially(m) do
        GC.@preserve words two akeys adata ashapes xd yd wd begin
            for (i, o) in enumerate(r.outputs)
                kind = o[2]
                if kind === :tensor || kind === :int || kind === :state
                    dsts[i] = Ptr{Cvoid}(pointer(words, 2 * i - 1))
                    dranks[i] = kind === :state ? 1 : 0
                    any_dst = true
                end
                want |= kind in (:tensors, :data, :array)
            end
            shapes = Ptr{Int64}[kind === :state ? pointer(two) : Ptr{Int64}(C_NULL) for (_, kind) in r.outputs]
            kp = Ptr{UInt8}[pointer(k) for k in akeys]
            dp = Ptr{Cvoid}[_data_ptr(d) for d in adata]
            sp = Ptr{Int64}[pointer(sh) for sh in ashapes]
            na = Int64(length(akeys))
            GC.@preserve shapes kp dp sp dsts dranks dtypes aranks adtypes begin
                _with_named(kw) do n, keys, kinds, numbers, integers, texts, tuples, handles
                    rc = ccall(_fp_member_call_named[], Int64,
                               (Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64,
                                Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64},
                                Ptr{Int64}, Ptr{Ptr{UInt8}}, Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64,
                                Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64,
                                Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64, Ptr{Float64},
                                Ptr{Int64}),
                               m.family, h, s.op, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols,
                               ya.dtype, _ptr(wa), wa.rows, wa.dtype, n, keys, kinds, numbers, integers, texts,
                               tuples, handles, na, na > 0 ? kp : C_NULL, na > 0 ? dp : C_NULL,
                               na > 0 ? aranks : C_NULL, na > 0 ? sp : C_NULL, na > 0 ? adtypes : C_NULL,
                               any_dst ? Int64(nout) : Int64(0), any_dst ? dsts : C_NULL, any_dst ? dranks : C_NULL,
                               any_dst ? shapes : C_NULL, any_dst ? dtypes : C_NULL, flags, value,
                               want ? result : Ptr{Int64}(C_NULL))
                    _check("call_named", rc)
                end
            end
        end
        if result[] != 0
            try
                notes = _result_notices(result[])
                for name in _result_names(result[])
                    fields[name] = _result_field(result[], name)
                end
            finally
                ccall(_fp_result_free[], Int64, (Int64,), result[])
            end
        end
    end
    notes === nothing || isempty(notes) || _emit_notices(notes)
    names, vals = Symbol[], Any[]
    for (i, (name, kind, cls, text, when)) in enumerate(r.outputs)
        kind in (:self, :none) && continue
        val = if kind === :tensor
            when && words[2i-1] == 0 ? nothing : MojolearnTensor(m, words[2i-1])
        elseif kind === :int
            words[2i-1]
        elseif kind === :state
            # (lane adapt2, lm3c (2): a state the manifest names no one class of (a block of one of several kinds,
            # another family's): the class the core answers for it, mojolearn_estimator_class)
            words[2i] == 0 ? nothing : _model(Estimator{Symbol(isempty(cls) ? _state_class_name(words[2i]) : cls)},
                                              words[2i], words[2i-1], Pair{Symbol,Any}[])
        elseif kind === :tensors
            ids = get(fields, name, nothing)
            ids === nothing ? nothing : MojolearnTensor[MojolearnTensor(m, Int64(id)) for id in vec(ids)]
        elseif kind === :scalar
            value[]
        else
            f = get(fields, name, nothing)
            isempty(text) ? f : _text_value(f, text)
        end
        val === nothing && when && continue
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
        s.refused = _core_text("estimator_method", rc)
        return s
    end
    s.op, s.fit_output, s.inputs, s.output = op[], fo[], inputs[], output[]
    s.output_dtype, s.role, s.query = od[], role[], query[]
    s.refused = nothing
    return s
end

@inline _usable(s) = s.refused === nothing || throw(MojolearnError(s.refused))
@inline _has(mask::Int64, bit::Integer) = (mask & bit) != 0

# The Julia eltype of a rows output: the labels' own for a classifier fitted on numeric labels (the core writes them),
# Int32 class indices for a fit on text labels (mapped through classes_ after the call), else the dtype the member
# writes (`said`, mojolearn_member_outputs), else the method's, else Float32: never a narrowing of what the member
# writes.
function _out_type(s::_Method, label_dtype::Int64, said::Int64)
    if s.role == _ROLE.class_codes && label_dtype >= 0
        return label_dtype == _DTYPE_TEXT ? Int32 : _type(label_dtype)
    end
    code = said >= 0 ? said : (s.output_dtype >= 0 ? s.output_dtype : _DTYPE_F32)
    T = _type(code)
    return T === UInt8 ? Float64 : T
end

# A Vector for a one-column output by the method's documented shape ("[n]", or "[n,t]" of a vector y), else a Matrix:
# how the language holds the core's rows x cols, not a size (the size is the core's answer). Only ever for one column:
# the core writes rows x cols elements, so an answer of more columns is held as a Matrix whatever the documented shape.
_out_vector(s::_Method, cols::Integer, y_matrix::Bool) = cols == 1 && (s.shape === :one || (s.shape === :t && !y_matrix))

# THE ASK of the two-call protocol (mojolearn_member_outputs): rows, columns and dtype of operation `op` of `state` for
# a coming call with `flags` (its query + 1) on `rows` x `features` X and `targets` y columns.
function _ask_outputs(family::Int64, state::Int64, op::Int64, flags::Int64, rows::Int64, features::Int64,
                      targets::Int64)
    out_rows, out_cols, out_dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(-1)
    rc = ccall(_fp_member_outputs[], Int64,
               (Int64, Int64, Int64, Int64, Int64, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               family, state, op, flags, rows, features, targets, out_rows, out_cols, out_dtype)
    _check("outputs", rc)
    return out_rows[], out_cols[], out_dtype[]
end

# The output size of a FIT OUTPUT (fit_predict!, fit_transform!): the model's own state asked with op = the fit's
# fit_output and MOJOLEARN_SIZE_FIT_OUTPUT (ABI 10, decision (e)): the core answers from the constructor settings and
# THIS input's rows / features whether the model is fitted or not (a refit on other X is never sized by the last fit),
# else refuses in the member's words. One ask per fit of a fit-output method, on the model itself (the unfitted twin
# made by name for a refit is gone: the header's flag answers it).
_ask_fit_output(m::Estimator, s::_Method, rows::Int64, features::Int64, targets::Int64, steps::Int64) =
    _serially(() -> _ask_outputs(m.family, m.handle, s.fit_output, _SIZE_FIT_OUTPUT | steps, rows, features, targets),
              m)

# A new unfitted state of estimator N made by name from `params`: restore_state's model, made from a SavedState's values
# (the saved model may be gone or of another process, so mojolearn_estimator_clone has no state to clone). A nested model
# among them is passed as it is while it is live in this process; one that was closed since (the core cloned its
# settings at the construction, so closing it was allowed) or that comes from another process (a deserialized
# SavedState) is made again from its own values for this construction (`made` collects those: the caller closes them
# once the construction returned, the core having cloned them).
function _remake(::Type{Estimator{N}}, params::Vector{Pair{Symbol,Any}}, made::Vector{AbstractEstimator}) where {N}
    given = Pair{Symbol,Any}[k => _remade_value(x, made) for (k, x) in params]
    return _construct(Estimator{N}, (; given...), ())
end

function _remade_value(x, made::Vector{AbstractEstimator})
    if x isa Estimator
        x.handle != 0 && x.session == _SESSION[] && return x
        r = _remake(typeof(x), x.params, made)
        push!(made, r)
        return r
    end
    # a list of models (plain, or of name => model pairs; "drop" / "passthrough" kept): each model as above
    _estimator_list(x) === nothing && return x
    one = e -> e isa Pair ? (first(e) => _remade_value(last(e), made)) : _remade_value(e, made)
    return x isa Tuple ? map(one, x) : Any[one(e) for e in x]
end

function _out_array(::Type{T}, vector::Bool, rows::Integer, cols::Integer) where {T}
    return vector ? Vector{T}(undef, rows) : Matrix{T}(undef, rows, cols)
end

# ---- fit

# The y of a fit (and the class word and label dtype it gives): a classifier's labels (the core encodes them), a raw y
# handed as given (MOJOLEARN_INPUT_Y_RAW: Harmony's batch covariates, no encoding, no cast), or a regressor's targets.
# A method without X (a forecaster's fit on its series) takes its target vector as ONE ROW of n values, as the C
# conformance runner hands it (capi/tests/capi_smoke.c `case_fit_of`). Returns (y argument, classes, label dtype,
# y_matrix).
function _fit_y(s::_Method, y, no_x::Bool)
    (y === nothing || !_has(s.inputs, _INPUT.y)) && return _NO_ARR, Int64(0), Int64(-1), false
    if _has(s.inputs, _INPUT.y_raw)
        a = y isa AbstractMatrix ? _matrix_arg(y, "y") : _vector_arg(y, "y", (Float32, Float64, Int32, Int64), Float64)
        return a, Int64(0), Int64(-1), y isa AbstractMatrix
    elseif _has(s.inputs, _INPUT.y_codes)
        # the generator offers no method whose class codes the core does not take as labels (julia_template.py
        # julia_method_reason); a state restored from another schema could still answer one
        _has(s.inputs, _INPUT.y_labels) ||
            throw(MojolearnError(:NotImplementedError, "NotImplementedError: $(s.estimator).$(s.name) takes class " *
                                                       "codes, not labels, through the C library"))
        ya = _labels_arg(y)
        return ya, _CLASSES_LABELS, ya.dtype, false
    end
    ya, y_matrix = _target_arg(y)
    no_x && !y_matrix && !s.y_rows && (ya = _Arr(ya.data, 1, ya.rows, ya.dtype, ya.copied))
    return ya, Int64(0), Int64(-1), y_matrix
end

# FIT by slot (fit!, fit_predict!, fit_transform!, partial_fit!): X (none for a method without X), the y the method
# takes, the weights, the fit keywords (partial_fit's `classes` among them: the header's keyword); the training rows'
# output of fit_predict! / fit_transform! from the same call. A fit method whose outputs are a RESULT (a width known only
# after the fit) is `_fit_result!`.
function _fit!(m::Estimator, s::_Method, X, y, w, kwargs)
    _usable(s)
    if s.rich_kw !== nothing && any(k -> (v = get(kwargs, Symbol(k), nothing); v !== nothing && !(v isa _Unset)),
                                    s.array_kw)
        # lane wire-gen2 (lack-a2 W10): a fit GIVEN keyword arrays sends them in the array block (the rich form)
        out = _call_rich(m, s, (), (; kwargs..., X = X, y = y, sample_weight = w), s.rich_kw::_Rich)
        m.fitted = true
        return out
    end
    (s.output == _OUTPUT.result || s.call === :result) && return _fit_result!(m, s, X, y, w, kwargs)
    h = _live(m)
    xa, steps = _x_arg(X, s)
    ya, classes, label_dtype, y_matrix = _fit_y(s, y, X === nothing)
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    kw = _keywords(kwargs, s.types, s.position_params)
    out = nothing
    oc = Int64(0)
    dst_dtype = Int64(0)
    if s.fit_output != 0
        # the training rows' output: sized by the core (the two-call protocol, ABI 10's refit flag), never by a width
        # guessed here. A fit without X (a label transformer's fit_transform!) asks with y's rows, as `_apply` does for a
        # call without X (audit-a3-julia F1: X's 0 rows were asked); the targets are y's columns as the caller gave y
        # (not the 1 x n row form a series fit hands the core)
        nrows = xa.data !== nothing ? xa.rows : (y === nothing ? Int64(0) : Int64(size(y, 1)))
        targets = y === nothing || ya.data === nothing ? Int64(0) : (y isa AbstractMatrix ? Int64(size(y, 2)) : Int64(1))
        orows, oc, said = _ask_fit_output(m, s, nrows, xa.cols, targets, steps)
        T = _out_type(s, label_dtype, said)
        out = _out_array(T, _out_vector(s, oc, y_matrix), orows, oc)
        dst_dtype = _code(T) | _LAYOUT_COLUMN_MAJOR
    end
    flags = (s.op == _OP_PARTIAL_FIT ? _OP_PARTIAL_FIT : Int64(0)) | steps
    xd, yd, wd = xa.data, ya.data, wa.data
    _serially(m) do
        GC.@preserve xd yd wd out begin
            _with_named(kw) do n, keys, kinds, numbers, integers, texts, tuples, _
                rc = ccall(_fp_member_fit[], Int64,
                           (Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid},
                            Int64, Int64, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Int64, Ptr{Ptr{UInt8}},
                            Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}}, Ptr{Ptr{Float64}}),
                           m.family, h, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols, ya.dtype,
                           _ptr(wa), wa.rows, wa.dtype, classes, flags, s.fit_output, _data_ptr(out),
                           out === nothing ? 0 : size(out, 1), oc, dst_dtype, n, keys, kinds, numbers, integers, texts,
                           tuples)
                _check("fit", rc)
            end
        end
    end
    _after_fit!(m, s, ya, label_dtype, y_matrix)
    out === nothing && return m
    isempty(s.positions) || return _from0(out)
    return s.role == _ROLE.class_codes && m.text_classes !== nothing ? _label_map(m.text_classes, out) : out
end

# What a fit leaves on the model: the labels' dtype and the y form (not changed by a partial_fit without y), classes_ of
# a fit on text labels read ONCE (every predict maps its class indices through it; only for an estimator that HAS
# classes_: lane W1C-GEN, audit-a2-r SN 1, HighlyVariableGenes takes text batches and has no classes_), the warnings.
function _after_fit!(m::Estimator, s::_Method, ya::_Arr, label_dtype::Int64, y_matrix::Bool)
    if s.op != _OP_PARTIAL_FIT || ya.data !== nothing
        m.label_dtype, m.y_matrix = label_dtype, y_matrix
        m.text_classes = label_dtype == _DTYPE_TEXT && haskey(_attributes(typeof(m)), "classes_") ?
                         Vector{String}(attribute(m, "classes_")) : nothing
    end
    m.fitted = true
    _has(m.mask, _CAN_NOTICES) && _warn_notices(m)
    return nothing
end

# A FIT METHOD WHOSE OUTPUTS ARE A RESULT (ABI 10, audit-p3-m-trees SHARED NEED 2: RandomTreesEmbedding's
# fit_transform, whose width is known only after the fit): mojolearn_member_call_named with op MOJOLEARN_OP_FIT, the
# flags' query field the method's fit_output, no dst; its outputs read by name from the RESULT. Labels, weights and the
# fit's class word do not travel through that entry (it takes a TEXT y for SCORE and TRANSFORM only, weights for
# SCORE only): what it refuses, the core refuses in words.
function _fit_result!(m::Estimator, s::_Method, X, y, w, kwargs)
    h = _live(m)
    xa, steps = _x_arg(X, s)
    ya, _, label_dtype, y_matrix = _fit_y(s, y, X === nothing)
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    out = _call!(m, h, _OP_FIT, s.fit_output | steps, xa, ya, wa, _keywords(kwargs, s.types, s.position_params),
                 nothing, 0, 0, nothing, true)
    _after_fit!(m, s, ya, label_dtype, y_matrix)
    return _shape_result(m, s, out)
end

# A RESULT's fields as the method gives them (lane W2-GEN): positions from 1 by field name, several fields in Python's
# tuple order (the manifest's outputs) as a NamedTuple (it iterates as that tuple: `a, b = kneighbors(m, X)`), a nested
# result ("a__b") as nested NamedTuples; one field: its value (a class index of a fit on text labels mapped through
# classes_, as a rows output is).
function _shape_result(m::Estimator, s::_Method, out)
    if out isa NamedTuple
        names = collect(keys(out))
        vals = Any[String(k) in s.positions ? _from0(v) : v for (k, v) in pairs(out)]
        if !isempty(s.outputs)
            order = sortperm([something(findfirst(==(String(k)), s.outputs), length(s.outputs) + i)
                              for (i, k) in enumerate(names)])
            names, vals = names[order], vals[order]
        end
        nt = NamedTuple{Tuple(names)}(Tuple(vals))
        return s.nested ? _nest(nt) : nt
    end
    out === nothing && return out
    isempty(s.positions) || return _from0(out)       # (one field: the method's one positions output)
    return s.role == _ROLE.class_codes && m.text_classes !== nothing && out isa AbstractArray{<:Integer} ?
           _label_map(m.text_classes, out) : out
end

# Fields "a__b" as nested NamedTuples (result.a.b), in the fields' first-seen order.
function _nest(nt::NamedTuple)
    groups = Pair{Symbol,Any}[]
    for (k, v) in pairs(nt)
        parts = split(String(k), "__"; limit = 2)
        head = Symbol(parts[1])
        if length(parts) == 1
            push!(groups, head => v)
        else
            i = findfirst(p -> first(p) === head, groups)
            inner = (Symbol(parts[2]) => v)
            if i === nothing
                push!(groups, head => Pair{Symbol,Any}[inner])
            else
                push!(last(groups[i]), inner)
            end
        end
    end
    vals = Any[last(g) isa Vector{Pair{Symbol,Any}} ? _nest((; last(g)...)) : last(g) for g in groups]
    return NamedTuple{Tuple(first.(groups))}(Tuple(vals))
end

# ABI 9: the warnings a fit left (mojolearn_estimator_notice), raised as Julia warnings with the Python warning's
# words, in Python's order; `category` is the Python warning class.
function _warn_notices(m::Estimator)
    found = Tuple{String,Int64}[]
    _serially(m) do
        count = Ref{Int64}(0)
        rc = ccall(_fp_estimator_notice[], Int64,
                   (Int64, Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                   m.family, m.handle, -1, C_NULL, 0, C_NULL, C_NULL, count)
        _check("estimator_notice", rc)
        for i in 0:count[]-1
            len = Ref{Int64}(0)
            cat = Ref{Int64}(0)
            rc = ccall(_fp_estimator_notice[], Int64,
                       (Int64, Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                       m.family, m.handle, i, C_NULL, 0, len, cat, C_NULL)
            _check("estimator_notice", rc)
            buf = Vector{UInt8}(undef, len[] + 1)
            rc = ccall(_fp_estimator_notice[], Int64,
                       (Int64, Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                       m.family, m.handle, i, buf, len[] + 1, len, cat, C_NULL)
            _check("estimator_notice", rc)
            push!(found, (String(resize!(buf, len[])), cat[]))
        end
    end
    return _emit_notices(found)
end

# The warnings read (text, category word), raised as Julia warnings after the core calls (outside every lock).
function _emit_notices(found::Vector{Tuple{String,Int64}})
    for (text, cat) in found
        category = 1 <= cat <= length(_NOTICE_CATEGORIES) ? _NOTICE_CATEGORIES[cat] : :Warning
        @warn text category = category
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

# ---- calls (predict, transform, predict_proba, score, ...)

# The y of a call (the template passes one to SCORE and TRANSFORM only, the two operations the header reads a y for): a
# classifier's or a label transformer's labels, numbers or text (TEXT y: ABI 9 for SCORE, ABI 10 for TRANSFORM; a label
# the fit did not see is a miss, the core's rule), a raw y as given, or a regressor's targets. No y: none is sent and
# the core refuses a call that needs one in Python's words.
function _call_y(s::_Method, y)
    if _has(s.inputs, _INPUT.y_raw)
        return y isa AbstractMatrix ? _matrix_arg(y, "y") :
               _vector_arg(y, "y", (Float32, Float64, Int32, Int64), Float64)
    end
    _has(s.inputs, _INPUT.y_codes) && return _labels_arg(y)
    return first(_target_arg(y))
end

# A call by slot (predict, transform, score, the query methods, a method without X, a method whose outputs are a
# RESULT): X (or none), the y and weights the method reads, its keywords. Rows outputs by THE TWO-CALL PROTOCOL; a
# SCORE's number; a RESULT's fields read by name (one field: its value; several: a NamedTuple).
function _apply(m::Estimator, s::_Method, X, y, w, kwargs)
    _usable(s)
    h = _live(m)
    xa, steps = _x_arg(X, s)
    flags = (s.query >= 0 ? s.query + 1 : Int64(0)) | steps
    kw = _keywords(s.call === :names ? _names_keywords(kwargs) : kwargs, s.types, s.position_params)
    # a y the C method does not read (KMeans.score(X, y=None): Python ignores it) is not sent
    ya = y === nothing || !_has(s.inputs, _INPUT.y) ? _NO_ARR : _call_y(s, y)
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    if s.sparse_out && xa.dtype == _LAYOUT_SPARSE
        # lane wire-gen2 (C60 "output" "same" / "csr"): the answer kept in a RESULT, returned in X's sparse form
        return _sparse_answer(X, _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true))
    end
    if s.call === :names
        # op NAMES (get_feature_names_out, lane W2-GEN feature 3): the RESULT's TEXT field "names", a Vector{String}
        r = _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true)
        names = r isa NamedTuple ? r.names : r
        return names === nothing ? String[] : Vector{String}(names)
    elseif s.output == _OUTPUT.scalar && s.call !== :result
        value = Ref{Float64}(0.0)
        _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, value, false)
        return value[]
    elseif s.output == _OUTPUT.result || s.call === :result
        # (lane W2-GEN feature 2: several, data-sized, X-less and keyword-sized outputs, every one kept in a RESULT)
        return _shape_result(m, s, _call!(m, h, s.op, flags, xa, ya, wa, kw, nothing, 0, 0, nothing, true))
    end
    # THE TWO-CALL PROTOCOL: ask (this call's flags and its input's rows: X's, or y's for a call without X, a label
    # transformer's; a query method is sized by its schema rule, or refused in words), allocate what the core answered,
    # call
    nrows = xa.data !== nothing ? xa.rows : ya.rows
    orows, oc, said = _serially(() -> _ask_outputs(m.family, h, s.op, flags, nrows, xa.cols, Int64(0)), m)
    T = _out_type(s, m.label_dtype, said)
    out = _out_array(T, _out_vector(s, oc, m.y_matrix), orows, oc)
    _call!(m, h, s.op, flags, xa, ya, wa, kw, out, oc, _code(T) | _LAYOUT_COLUMN_MAJOR, nothing, false)
    # (a rows method has one output: any position mark is that output's: a tree's apply leaves, from 1)
    isempty(s.positions) || return _from0(out)
    return s.role == _ROLE.class_codes && m.text_classes !== nothing ? _label_map(m.text_classes, out) : out
end

# Python's positional keywords given positionally (the generated method's optional arguments after its inputs, the
# manifest's "python_positional"): merged into the keywords; one not given (`_UNSET`) leaves a keyword of that name as
# it is.
_with_positional(kwargs, given::NamedTuple) = (; kwargs..., (k => v for (k, v) in pairs(given) if !(v isa _Unset))...)

# get_feature_names_out's input_features: a list of texts (one String or Symbol given alone is a list of one)
function _names_keywords(kwargs)
    haskey(kwargs, :input_features) || return kwargs
    x = kwargs[:input_features]
    x isa _TextLike || return kwargs
    return (; kwargs..., input_features = [String(x)])
end

# Python's result object of a method (the manifest's "result_object", STL fit's DecomposeResult): a NamedTuple of those
# attributes of the fitted state, read after the call (the generated method returns it instead of the call's own).
_result_object(m::Estimator, s::_Method, _) =
    NamedTuple{Tuple(Symbol.(s.result_object))}(Tuple(attribute(m, a) for a in s.result_object))

# THE PROTOCOL METHODS (the manifest's "protocol": Python's __len__, __iter__, __getitem__) in Julia's own protocol:
# Base.length, Base.iterate and Base.getindex (generated per estimator). Julia counts from 1, Python (and the core) from
# 0: model[i] asks for candidate i - 1. A ParameterGrid / ParameterSampler answers a candidate as the positions of its
# values in each grid entry's list (`choices`), turned back into a Dict of the caller's values (`_grid_candidate`).
_protocol_length(m::Estimator, s::_Method) = Int(_apply(m, s, nothing, nothing, nothing, NamedTuple()))

function _protocol_getindex(m::Estimator, s::_Method, i::Integer)
    r = _apply(m, s, nothing, nothing, nothing, (ind = Int64(i) - 1,))
    return m.grid === nothing ? r : _grid_candidate(m, vec(r.choices))
end

function _protocol_iterate(m::Estimator, s::_Method, st)
    if st === nothing
        r = _apply(m, s, nothing, nothing, nothing, NamedTuple())     # every item at once (one call)
        items = m.grid === nothing ? r : Any[_grid_candidate(m, view(r.choices, i, :)) for i in 1:size(r.choices, 1)]
        st = (items, 1)
    end
    items, i = st
    i > length(items) && return nothing
    return (items[i], (items, i + 1))
end

# One member call: mojolearn_member_call, or mojolearn_member_call_named when keywords are given (the core checks
# them and refuses an unknown one in Python's words), when there is no X (a method without X, or an optional X not
# given) or when the method's outputs are a RESULT (`want_result`: its fields are read by name and returned, the result
# freed). `out`: the Julia array the core writes (nothing for SCORE and a RESULT).
function _call!(m, h, op::Int64, flags::Int64, xa, ya, wa, kw::_Named, out, oc, dst_dtype, value, want_result::Bool)
    xd, yd, wd = xa.data, ya.data, wa.data
    rows = out === nothing ? 0 : size(out, 1)      # the rows the core answered (the two-call protocol)
    vp = value === nothing ? Ptr{Float64}(C_NULL) : value
    # (got, notes): the call's value and, when it kept a RESULT, that RESULT's warnings (ABI 11), raised after the call,
    # outside the lock; a call without a RESULT allocates nothing for them
    got, notes = _serially(m) do
        GC.@preserve xd yd wd out value begin
            if isempty(kw.keys) && !want_result && xd !== nothing
                rc = ccall(_fp_member_call[], Int64,
                           (Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64,
                            Ptr{Cvoid}, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Int64, Ptr{Float64}),
                           m.family, h, op, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols, ya.dtype,
                           _ptr(wa), wa.rows, wa.dtype, _data_ptr(out), rows, oc, dst_dtype, flags, vp)
                _check("call", rc)
                return nothing, nothing
            else
                shape = Int64[rows, oc]
                ndst = out === nothing ? 0 : 1
                dsts = Ptr{Cvoid}[_data_ptr(out)]
                ranks = Int64[out isa AbstractVector ? 1 : 2]
                dtypes = Int64[dst_dtype]
                result = Ref{Int64}(0)
                GC.@preserve shape dsts ranks dtypes begin
                    shapes = Ptr{Int64}[pointer(shape)]
                    GC.@preserve shapes begin _with_named(kw) do n, keys, kinds, numbers, integers, texts, tuples, handles
                        rc = ccall(_fp_member_call_named[], Int64,
                                   (Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64,
                                    Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64},
                                    Ptr{Int64}, Ptr{Ptr{UInt8}}, Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64,
                                    Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64,
                                    Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}}, Ptr{Int64}, Int64, Ptr{Float64},
                                    Ptr{Int64}),
                                   m.family, h, op, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols,
                                   ya.dtype, _ptr(wa), wa.rows, wa.dtype, n, keys, kinds, numbers, integers, texts,
                                   tuples, handles, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, ndst, dsts, ranks,
                                   shapes, dtypes, flags, vp, result)
                        _check("call_named", rc)
                    end end
                end
                # the RESULT the call kept (a method whose outputs are one): its fields read by name, then freed; a
                # result kept by any other method is freed at once
                r = result[]
                r == 0 && return nothing, nothing
                try
                    found = _result_notices(r)
                    return (want_result ? _result_fields(r) : nothing), found
                finally
                    ccall(_fp_result_free[], Int64, (Int64,), r)
                end
            end
        end
    end
    notes === nothing || isempty(notes) || _emit_notices(notes)
    return got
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
attribute(m::Estimator, name::Symbol) = attribute(m, String(name))

function attribute(m::Estimator{N}, name::AbstractString) where {N}
    # lane adapt2 (offer.attribute_answer): the class's constant (no read), the construction value (get_params), a dict
    # over the manifest's keys, an Int read whose sentinel is `nothing`
    answer = get(_answers(Estimator{N}), name, nothing)
    if answer !== nothing
        answer[1] === :class_value && return answer[2]
        answer[1] === :param && return get_params(m, name)
        answer[1] === :json_of && return _call_rich(m, answer[2], (), NamedTuple())
    end
    h = _live(m)
    est = String(N)
    # lane wire-gen (ABI 13): the model itself (the manifest's "self"); a byte attribute holding a text ("text"); a
    # list of byte strings ("ragged_lengths": Vector{Vector{UInt8}}, read as stored)
    name in _selves(Estimator{N}) && return m
    if answer !== nothing
        values = _attribute_value(m, est, h, name, Int64(1), answer[1] === :dict_keys ? Int64(1) : Int64(3), false)
        return answer[1] === :dict_keys ? _dict_attribute(values, answer[2]) : _sentinel_attribute(values, answer[2])
    end
    form = get(_texts(Estimator{N}), name, nothing)
    form === nothing || return _text_value(_raw_attribute(m, est, h, name, -1), form)
    if name in _raggeds(Estimator{N})
        return _serially(m) do
            items = Ref{Int64}(-1)
            _check("attribute", ccall(_fp_estimator_attribute_items[], Int64, (Cstring, Int64, Cstring, Ptr{Int64}),
                                      est, h, name, items))
            Vector{UInt8}[_raw_attribute(m, est, h, name, i) for i in 0:items[]-1]
        end
    end
    # lane W2-GEN: Python's monitor_ object (the manifest's "compose"): a NamedTuple of its attribute reads and
    # parameter values
    compose = get(_composes(Estimator{N}), name, nothing)
    compose === nothing || return _compose(m, compose)
    entry = get(_attributes(Estimator{N}), name, nothing)
    rank, want = entry === nothing ? (_attribute_rank(est, name), Int64(-1)) : entry
    rank == _ATTR_NONE && return nothing          # always Python's None ("none": true): no C read
    rank == _ATTR_STATE && return _state_attribute(m, h, name)
    value = _attribute_value(m, est, h, name, rank, want, entry === nothing)
    # an attribute of positions (support_, core_sample_indices_, ...): from 1
    return name in _positions(Estimator{N}) ? _from0(value) : value
end

function _compose(m::Estimator, spec)
    fields, params = spec
    names = Symbol[first(p) for p in fields]
    vals = Any[attribute(m, last(p)) for p in fields]
    for p in params
        push!(names, first(p))
        push!(vals, get_params(m, last(p)))
    end
    return NamedTuple{Tuple(names)}(Tuple(vals))
end

function _attribute_value(m::Estimator, est::String, h::Int64, name::AbstractString, rank::Integer, want::Integer,
                          unknown::Bool)
    entry = unknown ? nothing : true
    return _serially(m) do
        # an attribute whose rank a setting decides, or of rank 3: its shape asked of the state
        (rank == _ATTR_SHAPE_BY_STATE || rank > 2) && return _read_shaped(m, est, h, name, want)
        if rank < 0 || entry === nothing
            items = Ref{Int64}(-1)
            rc = ccall(_fp_estimator_attribute_items[], Int64, (Cstring, Int64, Cstring, Ptr{Int64}), est, h, name,
                       items)
            _check("attribute", rc)
            if items[] >= 0
                return Any[_read_attribute(m, est, h, name, i, -1, want) for i in 0:items[]-1]
            end
        end
        return _read_attribute(m, est, h, name, -1, rank, want)
    end
end

function _attribute_rank(est::String, name::AbstractString)
    rank = Ref{Int64}(0)
    dtype = Ref{Int64}(0)
    rc = ccall(_fp_estimator_attribute_info[], Int64,
               (Cstring, Cstring, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               est, name, 0, C_NULL, 0, C_NULL, rank, dtype)
    _check("attribute", rc)
    return rank[]
end

# An attribute whose shape the STATE gives (ABI 10, decision (f): mojolearn_estimator_attribute_shape): a rank 0 .. 2
# answer is read as any attribute of that rank; a rank-3 one is the row-major words of rows x n_features_in_ x
# (cols / n_features_in_), copied once and viewed in Julia's index order without a second copy (a PermutedDimsArray, as
# a function's output of rank above 2).
function _read_shaped(m::Estimator, est::String, h::Int64, name::AbstractString, want::Integer)
    rank = Ref{Int64}(0)
    ext = zeros(Int64, 3)
    _check("attribute_shape", ccall(_fp_estimator_attribute_shape[], Int64,
                                    (Cstring, Int64, Cstring, Ptr{Int64}, Ptr{Int64}), est, h, name, rank, ext))
    r = rank[]
    r <= 2 && return _read_attribute(m, est, h, name, -1, r, want)
    rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _attribute_copy(est, h, name, -1, C_NULL, 0, -1, rows, cols, dtype)
    code = want >= 0 ? Int64(want) : dtype[]
    T = _type(code)
    T === UInt8 && (T = Float64; code = _DTYPE_F64)
    buf = Vector{T}(undef, rows[] * cols[])
    if length(buf) > 0
        GC.@preserve buf _attribute_copy(est, h, name, -1, pointer(buf), sizeof(buf), code, rows, cols, dtype)
    end
    return PermutedDimsArray(reshape(buf, ext[3], ext[2], ext[1]), (3, 2, 1))
end

# A HANDLE-VALUED attribute (ABI 10, decision (d): mojolearn_estimator_result): each handle the result names is a NEW
# state this call owns, made into a model of ITS class at once (freed by its finalizer like any other). ABI 11
# (decision (m)): the class is the core's answer for the state (mojolearn_estimator_class; the family matching over the
# nested models and the estimator list is gone); if a class cannot be read, every state of the result is freed and the
# core's words raised.
function _state_attribute(m::Estimator, h::Int64, name::AbstractString)
    result = Ref{Int64}(0)
    handles, families = _serially(m) do
        _check("estimator_result", ccall(_fp_estimator_result[], Int64, (Int64, Cstring, Ptr{Int64}), h, name, result))
        r = result[]
        try
            (_result_field(r, String(name)), _result_field(r, "family"))
        finally
            ccall(_fp_result_free[], Int64, (Int64,), r)
        end
    end
    hs = handles isa AbstractArray ? Int64.(vec(handles)) : Int64[handles]
    fs = families isa AbstractArray ? Int64.(vec(families)) : Int64[families]
    classes = try
        # new states of a kind not known yet: the process-wide lock ("THREADS"), once per attribute read
        _locked(() -> Symbol[_state_class_name(hd) for hd in hs], _PROCESS_LOCK)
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
    foreach(_adopt_labels!, models)
    return handles isa AbstractArray ? models : models[1]
end

# The class of a state the core made (ABI 11, mojolearn_estimator_class: THE TEXT BUFFER PROTOCOL, a NULL buffer asks the
# length): the estimator's Python class name, as a Symbol (the model's type parameter). Called under the state's lock.
function _state_class_name(h::Int64)
    len = Ref{Int64}(0)
    _check("estimator_class", ccall(_fp_estimator_class[], Int64, (Int64, Ptr{UInt8}, Int64, Ptr{Int64}), h, C_NULL, 0,
                                    len))
    buf = Vector{UInt8}(undef, len[] + 1)
    _check("estimator_class", ccall(_fp_estimator_class[], Int64, (Int64, Ptr{UInt8}, Int64, Ptr{Int64}), h, buf,
                                    length(buf), len))
    return Symbol(String(resize!(buf, len[])))
end

# A model the core made fitted (a loaded model, a handle-valued attribute's): a classifier's labels as its classes_
# holds them (TEXT: its classes read once, predict maps its indices through them; numbers: the labels' dtype). An
# unfitted state (a specification) keeps none.
function _adopt_labels!(m::Estimator{N}) where {N}
    (_has(m.mask, _CAN_CLASSIFIER) && haskey(_attributes(Estimator{N}), "classes_")) || return m
    rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    est = String(N)
    ok = _serially(m) do
        rc = ccall(_fp_estimator_attribute[], Int64,
                   (Cstring, Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                   est, m.handle, "classes_", C_NULL, 0, -1, rows, cols, dtype)
        rc == 0
    end
    ok || return m
    m.fitted = true
    m.label_dtype = dtype[]
    dtype[] == _DTYPE_TEXT && (m.text_classes = Vector{String}(attribute(m, "classes_")))
    return m
end
# One attribute (item < 0) or one item of a list attribute, sized, then copied once by the core in Julia's layout.
# `rank` -1 (an item): a 1 x n item is a Vector, any other a Matrix.
function _read_attribute(m::Estimator, est::String, h::Int64, name::AbstractString, item::Integer, rank::Integer,
                         want::Integer)
    rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _attribute_copy(est, h, name, item, C_NULL, 0, -1, rows, cols, dtype)
    r, c, d = rows[], cols[], dtype[]
    # ABI 11: an attribute the core answers as Python's None (MOJOLEARN_DTYPE_NONE, rows 0, cols 0): nothing
    d == _DTYPE_NONE && return nothing
    if d == _DTYPE_TEXT
        # a TEXT attribute (or item) is rows 1 x cols = its BYTE COUNT, every NUL included (capi/mojolearn_core.h
        # MOJOLEARN_DTYPE_TEXT): cols bytes, copied as stored, split at the NULs; an item holding one value (a class of
        # a text classes_ read by item) is that String
        buf = Vector{UInt8}(undef, c)
        GC.@preserve buf c > 0 && _attribute_copy(est, h, name, item, pointer(buf), c, -1, rows, cols, dtype)
        texts = String[String(t) for t in split(String(buf), '\0'; keepempty = true)][1:end-1]
        return item >= 0 && length(texts) == 1 ? texts[1] : texts
    elseif d == _DTYPE_U8
        # a BYTE attribute (a Python bool or bool array): one byte per element, copied as stored; nonzero = true
        buf = Vector{UInt8}(undef, r * c)
        GC.@preserve buf r * c > 0 && _attribute_copy(est, h, name, item, pointer(buf), r * c, -1, rows, cols, dtype)
        bits = buf .!= 0x00
        rank == 0 && length(bits) == 1 && return bits[1]
        return (rank == 2 || (rank < 0 && r > 1)) ? permutedims(reshape(bits, c, r)) : bits
    end
    if want < 0 && (d == _DTYPE_U32 || d == _DTYPE_I8 || d == _DTYPE_C64 || d == _DTYPE_C128)
        # ABI 11 (THE ONE dtype table): a uint32 / int8 / complex attribute in its own Julia type, copied as stored
        # (dst_dtype -1, row-major: the converting copy takes the four reals only), a matrix viewed in Julia's order
        T = _io_type(d)
        buf = Vector{T}(undef, r * c)
        GC.@preserve buf r * c > 0 && _attribute_copy(est, h, name, item, pointer(buf), r * c * sizeof(T), -1, rows,
                                                       cols, dtype)
        rank == 0 && length(buf) == 1 && return buf[1]
        return (rank == 2 || (rank < 0 && r != 1)) ? permutedims(reshape(buf, c, r)) : buf
    end
    code = name == "classes_" && m.label_dtype >= 0 ? m.label_dtype : want >= 0 ? Int64(want) : d
    T = _type(code)
    T === UInt8 && (T = Float64; code = _DTYPE_F64)
    matrix = rank == 2 || (rank < 0 && r != 1)
    out = matrix ? Matrix{T}(undef, r, c) : Vector{T}(undef, r * c)
    if r * c > 0
        GC.@preserve out _attribute_copy(est, h, name, item, pointer(out), r * c * sizeof(T),
                                         matrix ? code | _LAYOUT_COLUMN_MAJOR : code, rows, cols, dtype)
    end
    return rank == 0 && length(out) == 1 ? out[1] : out
end

# lane wire-gen (ABI 13): an attribute's (or item's) bytes AS STORED (a text, a byte string), one copy
function _raw_attribute(m::Estimator, est::String, h::Int64, name::AbstractString, item::Integer)
    rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _attribute_copy(est, h, name, item, C_NULL, 0, -1, rows, cols, dtype)
    n = dtype[] == _DTYPE_TEXT ? rows[] * cols[] : rows[] * cols[] * _elem(dtype[])
    buf = Vector{UInt8}(undef, n)
    GC.@preserve buf n > 0 && _attribute_copy(est, h, name, item, pointer(buf), n, -1, rows, cols, dtype)
    return buf
end

# lane wire-gen (G2): bytes the core answers as a text: "utf8" a String, "json" its JSON text as a String (the package
# depends on no JSON reader: the caller parses it), "bool" a BitVector, "uint8" the bytes; any other form as given.
function _text_value(x, form)
    x === nothing && return nothing
    bytes = x isa Vector{UInt8} ? x : x isa AbstractString ? Vector{UInt8}(codeunits(x)) :
            x isa AbstractVector{<:AbstractString} ? Vector{UInt8}(codeunits(join(x))) : nothing
    bytes === nothing && return x
    if form == "utf8" || form == "json"
        n = findlast(!=(0x00), bytes)
        return String(n === nothing ? UInt8[] : bytes[1:n])
    end
    form == "bool" && return bytes .!= 0x00
    return bytes
end

function _attribute_copy(est, h, name, item, dst, bytes, dst_dtype, rows, cols, dtype)
    if item < 0
        rc = ccall(_fp_estimator_attribute[], Int64,
                   (Cstring, Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                   est, h, name, dst, bytes, dst_dtype, rows, cols, dtype)
    else
        rc = ccall(_fp_estimator_attribute_item[], Int64,
                   (Cstring, Int64, Cstring, Int64, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                   est, h, name, item, dst, bytes, dst_dtype, rows, cols, dtype)
    end
    _check("attribute", rc)
    return nothing
end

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
    v = _keywords(kwargs, _param_types(Estimator{N}), _position_params(Estimator{N}))
    lent = _lend!(v)        # ABI 11: a new ARRAY / INTEGERS value is lent; it replaces the old one's buffer below
    _serially(m) do
        _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
            rc = ccall(_fp_estimator_set_params[], Int64,
                       (Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                        Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}),
                       h, n, keys, kinds, numbers, integers, texts, tuples, handles)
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
function get_params(m::Estimator{N}, key::Union{Symbol,AbstractString}) where {N}
    value = _get_params(m, key)
    # a position parameter (the manifest's "positions") from 1, as it was given
    return String(key) in _position_params(Estimator{N}) ? _from0(value) : value
end

function _get_params(m::Estimator, key::Union{Symbol,AbstractString})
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
        if held !== nothing && UInt(pointer(held)) == reinterpret(UInt64, handle[])
            i = findfirst(p -> String(first(p)) == k, m.params)
            i === nothing || return last(m.params[i])
        end
    end
    kd == _VALUE.int && return integer[]
    kd == _VALUE.float && return number[]
    kd == _VALUE.bool && return number[] != 0
    kd == _VALUE.str && return String(resize!(buf, len[]))
    kd == _VALUE.None && return nothing
    kd == _VALUE.texts && return String[String(t) for t in split(String(resize!(buf, len[])), '\x1f')]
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
# get_param answered size the buffers, one call). An ARRAY's columns are its *number (0: a vector), as it was given.
function _param_items(m::Estimator{N}, h::Int64, k::String, kind::Int64, number::Float64, count::Int64) where {N}
    is_dict = kind == _VALUE.dict
    # INTEGERS and (ABI 11) DATETIMES answer their exact int64 elements
    exact = kind == _VALUE.integers || kind == _VALUE_DATETIMES
    nums = Vector{Float64}(undef, exact ? 0 : (is_dict ? 2 * count : count))
    ints = Vector{Int64}(undef, exact ? count : 0)
    n, tlen = Ref{Int64}(0), Ref{Int64}(0)
    texts = UInt8[]
    # a part not asked for is NULL (not written; an empty Julia vector's pointer need not be NULL, and the core refuses a
    # non-NULL part too short for the value)
    items(np, ip, tp) = ccall(_fp_estimator_get_param_items[], Int64,
                              (Int64, Cstring, Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{UInt8}, Int64, Ptr{Int64},
                               Ptr{Int64}),
                              h, k, np, length(nums), ip, length(ints), tp, length(texts), n, tlen)
    _serially(m) do
        if is_dict
            # a dict with text keys: its keys joined in the text part, sized by a first call that asks the lengths
            _check("estimator_get_param_items", items(C_NULL, C_NULL, C_NULL))
            resize!(nums, tlen[] > 0 ? n[] : 2 * n[])
            resize!(texts, tlen[] > 0 ? tlen[] + 1 : 0)
        end
        GC.@preserve nums ints texts begin
            _check("estimator_get_param_items",
                   items(isempty(nums) ? Ptr{Float64}(C_NULL) : pointer(nums),
                         isempty(ints) ? Ptr{Int64}(C_NULL) : pointer(ints),
                         isempty(texts) ? Ptr{UInt8}(C_NULL) : pointer(texts)))
        end
    end
    # an array's columns: get_param's *number where the core answers them; it answers 0 for an ARRAY today (its columns
    # live in the value's `cols`: SHARED NEED), so a matrix the model was given keeps its column count here
    given = findfirst(p -> String(first(p)) == k, m.params)
    cols = Int(number) > 0 ? Int(number) :
           (given !== nothing && last(m.params[given]) isa AbstractMatrix ? size(last(m.params[given]), 2) : 0)
    if kind == _VALUE_DATETIMES
        # nanoseconds since 1970 back to DateTime (millisecond resolution, Julia's DateTime)
        dts = Dates.DateTime[Dates.DateTime(Dates.UTM(Dates.UNIXEPOCH + fld(n, 1_000_000))) for n in ints]
        return cols > 0 ? permutedims(reshape(dts, cols, :)) : dts
    elseif kind == _VALUE.integers
        return cols > 0 ? permutedims(reshape(ints, cols, :)) : ints
    elseif is_dict
        if tlen[] > 0
            ks = split(String(resize!(texts, tlen[])), '\x1f')
            return Dict{String,Float64}(String(ks[i]) => nums[i] for i in 1:n[])
        end
        return Dict{Float64,Float64}(nums[i] => nums[n[] + i] for i in 1:n[])
    elseif kind == _VALUE.array
        return cols > 0 ? permutedims(reshape(nums, cols, :)) : nums
    end
    # NUMBERS: a Python tuple where the parameter takes a tuple and no list, else a list
    vtype = split(get(_param_types(Estimator{N}), k, ""), '|')
    return ("tuple" in vtype && !("list" in vtype)) ? Tuple(nums) : nums
end

# mojolearn_estimator_get_param (ABI 9 amended: *text_length before *handle)
_get_param(h, k, kind, number, integer, buf, len, handle) =
    ccall(_fp_estimator_get_param[], Int64,
          (Int64, Cstring, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}),
          h, k, kind, number, integer, buf, length(buf), len, handle)

function get_params(m::Estimator{N}) where {N}
    out = Dict{Symbol,Any}()
    for p in _param_names(Estimator{N})
        try
            out[Symbol(p)] = get_params(m, p)
        catch err
            # a tuple / array / dict default the model was not given: the C library answers its count only, so it
            # is left out here (the core's default holds); every other refusal is raised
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
fitted_digest(m::Estimator) = _digest(m, _fp_member_digest, "member_digest")

"""
    training_digest(model)

The digest of a fitted model's training records (iteration counts, losses, convergence): 64 lowercase hex digits,
apart from `fitted_digest`, so a fit that reaches the same model by another path is told apart. Served for every
estimator; a model of a `fast` library has none (refused in words).
"""
training_digest(m::Estimator) = _digest(m, _fp_member_training_digest, "member_training_digest")

# The fitted digests (ABI 7 / ABI 10): 64 hex digits and a NUL into a 65-byte buffer, one call.
function _digest(m::Estimator, fp::Ref{Ptr{Cvoid}}, what::String)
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
numeric_mode_used(m::Estimator) = _used(m).mode == _MODE_FAST ? :fast : :identical

"""
    vendor_used(model)

The vendor whose kernels the model runs: `:cpu`, `:metal`, `:cuda` or `:hip` (Python's `vendor_used()`). Needs no fit.
"""
function vendor_used(m::Estimator)
    v = _used(m).vendor
    return 0 <= v < length(_VENDORS) ? _VENDORS[v + 1] : :unknown
end

# mojolearn_member_used (ABI 10): the column the state runs on, from its route record. One call.
function _used(m::Estimator)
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
function mojolearn_version()
    len = Ref{Int64}(0)
    _check("core_version", ccall(_fp_core_version[], Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), C_NULL, 0, len))
    buf = Vector{UInt8}(undef, len[] + 1)
    _check("core_version", ccall(_fp_core_version[], Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), buf, length(buf), len))
    return String(resize!(buf, len[]))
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
    # a construction that names the source state: under the state's lock, or the process-wide one ("THREADS")
    _serially(m) do
        _check("estimator_clone", ccall(_fp_estimator_clone[], Int64, (Int64, Ptr{Int64}, Ptr{Int64}), h, family, state))
    end
    c = _model(Estimator{N}, state[], family[], copy(m.params))
    c.grid = m.grid === nothing ? nothing : copy(m.grid)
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
function save_model(m::Estimator{N}) where {N}
    _model_file_or_refuse(N)
    h = _live(m)
    len = Ref{Int64}(0)
    # the sizing call keeps the built file on the state until the copy call: the two are one operation of the state
    return _serially(m) do
        _check("model_save", ccall(_fp_model_save[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), m.family, h,
                                   C_NULL, 0, len))
        buf = Vector{UInt8}(undef, len[])
        _check("model_save", ccall(_fp_model_save[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), m.family, h,
                                   buf, length(buf), len))
        buf
    end
end
save_model(path::AbstractString, m::Estimator) = (write(path, save_model(m)); path)

"""
    load_model(Estimator, bytes) -> model
    load_model(Estimator, path) -> model

A fitted model of the class `Estimator` (`load_model(KMeans, "model.mojolearn")`) from a model file's bytes, or from
the file at `path`, as `save_model` (or the Python package's `save`) wrote it. Name the class the file was saved
from: a file of another class is refused in words.
"""
# ABI 11 (decision (m)): the loaded state's CLASS is the core's answer (mojolearn_estimator_class), so a file of another
# class of the same member family (a Ridge file loaded as LinearRegression) is refused here and its state freed.
function load_model(::Type{Estimator{N}}, bytes::AbstractVector{UInt8}) where {N}
    _model_file_or_refuse(N)
    data = bytes isa Vector{UInt8} ? bytes : Vector{UInt8}(bytes)
    family, state = Ref{Int64}(-1), Ref{Int64}(0)
    # a construction that runs the member's NEW and IMPORT; the kind is known only after it: the process-wide lock
    held = _locked(_PROCESS_LOCK) do
        GC.@preserve data _check("model_load", ccall(_fp_model_load[], Int64,
                                                     (Ptr{UInt8}, Int64, Int64, Ptr{Int64}, Ptr{Int64}), data,
                                                     length(data), _DEVICE_DEFAULT, family, state))
        try
            _state_class_name(state[])
        catch
            ccall(_fp_member_free[], Int64, (Int64, Int64), family[], state[])
            rethrow()
        end
    end
    if held !== N
        ccall(_fp_member_free[], Int64, (Int64, Int64), family[], state[])
        throw(MojolearnError(:TypeError, "TypeError: the model file holds a $held, not a $N: load it with its own " *
                                         "class"))
    end
    m = _model(Estimator{N}, state[], family[], Pair{Symbol,Any}[])
    m.fitted = true
    return _adopt_labels!(m)
end
load_model(::Type{Estimator{N}}, path::AbstractString) where {N} = load_model(Estimator{N}, read(path))

# Model files only for an estimator the core saves (the manifest's "model_file", lane W2-GEN feature 5): any other is
# refused in words before any core call.
function _model_file_or_refuse(N::Symbol)
    _model_file(Estimator{N}) && return nothing
    throw(MojolearnError(:NotImplementedError, "NotImplementedError: $N has no model file (the core saves no model of " *
                                               "this class)"))
end

"""
    model_format(bytes)
    model_format(path)

The format tag of a model file ("mojolearn-kmeans-1", ...), read without loading it.
"""
function model_format(bytes::AbstractVector{UInt8})
    data = bytes isa Vector{UInt8} ? bytes : Vector{UInt8}(bytes)
    len = Ref{Int64}(0)
    buf = GC.@preserve data begin
        _check("model_format", ccall(_fp_model_format[], Int64, (Ptr{UInt8}, Int64, Ptr{UInt8}, Int64, Ptr{Int64}),
                                     data, length(data), C_NULL, 0, len))
        b = Vector{UInt8}(undef, len[] + 1)
        _check("model_format", ccall(_fp_model_format[], Int64, (Ptr{UInt8}, Int64, Ptr{UInt8}, Int64, Ptr{Int64}),
                                     data, length(data), b, length(b), len))
        b
    end
    return String(resize!(buf, len[]))
end
model_format(path::AbstractString) = model_format(read(path))

"""
    mojolearn_column()

The column every model of this session runs on: the loaded core library's `device` (`:cpu` or `:gpu`), `vendor`
(`:cpu`, `:metal`, `:cuda` or `:hip`) and `numeric_mode` (`:identical` or `:fast`). The library is chosen when the
package loads, by MOJOLEARN_LIB_NAME (default: the CPU column, identical).
"""
mojolearn_column() = _COLUMN[]

function _read_column()
    d, v, mo = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _check("core_column", ccall(_fp_core_column[], Int64, (Ptr{Int64}, Ptr{Int64}, Ptr{Int64}), d, v, mo))
    vendor = 0 <= v[] < length(_VENDORS) ? _VENDORS[v[] + 1] : :unknown
    return (device = d[] == _DEVICE_GPU ? :gpu : :cpu, vendor = vendor,
            numeric_mode = mo[] == _MODE_FAST ? :fast : :identical)
end

# ---- save and restore

"""
    SavedState

A fitted model's native state as plain Julia data (`save_state`): its estimator, the values it was made with and
every fitted block's bytes. `Serialization.serialize` writes it like any Julia value; `restore_state` brings the
model back. The bytes are in this machine's byte order; restore with a library of the same C API version.
"""
struct SavedState
    estimator::String
    params::Vector{Pair{Symbol,Any}}
    abi::Int64
    schema_hash::Int64
    classes::Int64
    blocks::Vector{Tuple{Int64,Int64,Int64,Int64,Vector{UInt8}}}   # (name, rows, cols, dtype, bytes)
    labels::Union{Nothing,Vector}
    label_dtype::Int64
    y_matrix::Bool
end

# The bytes of one element of a block of `dtype` (THE ONE dtype table; a TEXT block is its bytes, cols its byte count;
# a complex element is its two parts)
function _elem(dtype::Integer)
    (dtype == _DTYPE_F64 || dtype == _DTYPE_I64 || dtype == _DTYPE_C64 || dtype == _DTYPE_DATETIME_NS) && return 8
    dtype == _DTYPE_C128 && return 16
    (dtype == _DTYPE_U8 || dtype == _DTYPE_I8 || dtype == _DTYPE_TEXT) && return 1
    (dtype == 6 || dtype == _DTYPE_BF16) && return 2      # F16 / BF16
    return 4
end

"""
    save_state(model) -> SavedState

Every fitted block of the model's native state, exported by the core (`mojolearn_member_export`), with the values the
model was made with: plain Julia data that outlives the process.
"""
function save_state(m::Estimator{N}) where {N}
    h = _live(m)
    blocks = Tuple{Int64,Int64,Int64,Int64,Vector{UInt8}}[]
    _serially(m) do
        count = Ref{Int64}(0)
        i = 0
        while i == 0 || i < count[]
            rows, cols, dtype, name = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
            _check("export", ccall(_fp_member_export[], Int64,
                                   (Int64, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64},
                                    Ptr{Int64}, Ptr{Int64}),
                                   m.family, h, i, _BLOCK_BY_INDEX, C_NULL, 0, rows, cols, dtype, name, count))
            count[] == 0 && break
            buf = Vector{UInt8}(undef, rows[] * cols[] * _elem(dtype[]))
            _check("export", ccall(_fp_member_export[], Int64,
                                   (Int64, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64},
                                    Ptr{Int64}, Ptr{Int64}),
                                   m.family, h, i, _BLOCK_BY_INDEX, buf, length(buf), rows, cols, dtype, name, count))
            push!(blocks, (name[], rows[], cols[], dtype[], buf))
            i += 1
        end
    end
    # classes_ beside the blocks (the blocks hold class codes only): numbers as the core keeps them, or the text classes
    # read once after the fit (the core's TEXT bytes, split into Strings)
    labels = m.label_dtype == _DTYPE_TEXT ? copy(m.text_classes) : m.label_dtype >= 0 ? attribute(m, "classes_") :
             nothing
    # the import's class count is the classes_ count (a classifier here is always fitted on labels: the core keeps them),
    # 0 for every other model: no shape read (mojolearn_member_shape answers a family without a reading of its own from
    # the record of a fit by name only, so a restored or loaded model would be refused)
    classes = labels === nothing ? 0 : length(labels)
    return SavedState(String(N), copy(m.params), _ABI_VERSION, SCHEMA_HASH, classes, blocks, labels, m.label_dtype,
                      m.y_matrix)
end

"""
    restore_state(saved::SavedState) -> model

A new model made BY NAME from the saved values, every saved block imported into it (the last completes it): it
predicts, scores and digests as the saved one did.
"""
function restore_state(saved::SavedState)
    saved.abi == _ABI_VERSION || throw(ArgumentError("this state was saved with C API version $(saved.abi); the " *
                                                     "loaded library has version $_ABI_VERSION"))
    N = Symbol(saved.estimator)
    # made by name from the saved values; a nested model closed since, or of the process that saved (a deserialized
    # state), is made again from its own values for the construction (`_remake`)
    made = AbstractEstimator[]
    m = try
        _remake(Estimator{N}, saved.params, made)
    finally
        foreach(close, made)
    end
    m.params = copy(saved.params)       # the values the model was given, not the copies made for the construction
    h = m.handle
    _serially(m) do
        final = length(saved.blocks)
        for (i, (name, rows, cols, dtype, bytes)) in enumerate(saved.blocks)
            rc = ccall(_fp_member_import[], Int64, (Int64, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Int64),
                       m.family, h, name, i == final ? _IMPORT_DONE : 0, bytes, rows, cols, dtype, saved.classes)
            _check("import", rc)
        end
        if saved.labels !== nothing
            # classes_ handed back: F64 / I64 words, or (ABI 9) the text classes packed as the fit took them (TEXT)
            if saved.label_dtype == _DTYPE_TEXT
                labels = _text_labels_arg(saved.labels).data
                code = _DTYPE_TEXT
            else
                labels = saved.label_dtype == _DTYPE_I32 || saved.label_dtype == _DTYPE_I64 ?
                         Vector{Int64}(saved.labels) : Vector{Float64}(saved.labels)
                code = eltype(labels) === Int64 ? _DTYPE_I64 : _DTYPE_F64
            end
            rc = ccall(_fp_member_labels_restore[], Int64, (Int64, Int64, Ptr{Cvoid}, Int64, Int64),
                       m.family, h, labels, length(saved.labels), code)
            _check("labels_restore", rc)
        end
    end
    m.label_dtype = saved.label_dtype
    m.y_matrix = saved.y_matrix
    m.text_classes = saved.label_dtype == _DTYPE_TEXT ? Vector{String}(saved.labels) : nothing
    m.fitted = true
    return m
end

Base.show(io::IO, s::SavedState) =
    print(io, "SavedState(", s.estimator, ": ", length(s.blocks), " blocks, C API version ", s.abi, ")")

# ---- the public functions (ABI 9; generated wrappers in functions_generated.jl)

mutable struct _Function
    path::String
    types::Dict{String,String}
    id::Int64
    out_names::Vector{String}
    out_kinds::Vector{Int64}
    gil_free::Bool                  # its describe flags carry MOJOLEARN_GIL_FREE: calls of it may run at once
    refused::Union{Nothing,String}
    # lane W2-GEN (generated from the manifest): the ARRAY LIST arguments (a Vector of arrays: the key once per item;
    # "named": a Dict / NamedTuple / Pairs of arrays, each keyed "<list>.<name>"), the outputs and values that are
    # positions, and the out= values (value name => output name: the caller's array is that output's dst)
    lists::Vector{String}
    named::Vector{String}
    positions::Vector{String}
    position_params::Vector{String}
    dst_of::Dict{String,String}
end
_Function(path, types; lists = String[], named = String[], positions = String[], position_params = String[],
          dst_of = Dict{String,String}()) =
    _Function(path, types, -1, String[], Int64[], false, "mojolearn: the package is not loaded",
              String[x for x in lists], String[x for x in named], String[x for x in positions],
              String[x for x in position_params], Dict{String,String}(dst_of))

# lane wire-gen (G2): a function's outputs finished as the manifest says: its text outputs decoded (`_text_value`), its
# "state" outputs (two int64 words: family, handle) the models of their class, and its result class's "parts"
# (Python's nested result object: QPResult.info) a NamedTuple of their fields under the part's name.
function _function_finish(out; texts = Dict{String,String}(), states = Dict{String,String}(),
                          parts = Pair{String,Vector{Pair{String,String}}}[])
    names = out isa NamedTuple ? collect(String.(keys(out))) : String[]
    vals = out isa NamedTuple ? Any[v for v in values(out)] : Any[out]
    single = !(out isa NamedTuple)
    if single
        names = [isempty(states) ? (isempty(texts) ? "" : first(keys(texts))) : first(keys(states))]
    end
    for (i, n) in enumerate(names)
        haskey(texts, n) && (vals[i] = _text_value(vals[i], texts[n]))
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

# Its id, found ONCE (a call by id looks nothing up), its thread word, and its visible outputs' names and kinds (schema
# reads: any thread, no lock).
function _resolve!(f::_Function)
    id = Ref{Int64}(-1)
    rc = ccall(_fp_function_find[], Int64, (Cstring, Ptr{Int64}), f.path, id)
    rc != 0 && (f.refused = _core_text("function_find", rc); return f)
    np, na, no, dev, mo, flags = (Ref{Int64}(0) for _ in 1:6)
    rc = ccall(_fp_function_describe[], Int64,
               (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
               id[], np, na, no, dev, mo, flags)
    rc != 0 && (f.refused = _core_text("function_describe", rc); return f)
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
        rc != 0 && (f.refused = _core_text("function_output", rc); return f)
        push!(names, String(resize!(buf, len[])))
        push!(kinds, kind[])
    end
    f.id, f.out_names, f.out_kinds, f.refused = id[], names, kinds, nothing
    f.gil_free = (flags[] & _GIL_FREE) != 0
    return f
end

@inline _function_serially(g, f::_Function) = f.gil_free ? g() : _locked(g, _PROCESS_LOCK)

# One array of a function as the core takes it: (data, rank, shape, dtype). A number is rank 0; a vector rank 1; a
# matrix rank 2 by the copy rule above (column-major as it is); an array of rank above 2 is ROW-MAJOR for the core: a
# PermutedDimsArray(A, (N, ..., 1)) over a dense Array of an accepted eltype is passed as its parent, any other is
# copied once (permutedims). Other eltypes are copied once into Float64 (Int64 for integers).
# A bfloat16 eltype: Base has none to name, so it is recognised by its name and size (Core.BFloat16 of Julia 1.11 and
# later, or BFloat16s.BFloat16): a 2-byte bits type named BFloat16. No package is a dependency for it.
_is_bf16(::Type{T}) where {T} = isbitstype(T) && sizeof(T) == 2 && nameof(T) === :BFloat16
_is_bf16(::Any) = false

function _function_array(a, key::AbstractString)
    _elt(T) = T <: _CoreReal ? T : T <: Integer ? Int64 : Float64
    # lane W2-GEN (feature 10): the element types the core takes beyond the four reals, passed as Julia holds them
    # (rank <= 2 column-major, above row-major as below): ComplexF32 (C64) / ComplexF64 (C128), UInt8 (U8), UInt32
    # (U32), Int8 (I8); a DateTime array as int64 nanoseconds since the Unix epoch (DATETIME_NS, converted once). Any
    # other complex eltype is converted once into ComplexF64.
    if a isa AbstractArray && (eltype(a) <: Union{Complex,UInt8,UInt32,Int8,Dates.DateTime} || _is_bf16(eltype(a))) &&
       !(eltype(a) <: _CoreReal)
        E = eltype(a)
        if _is_bf16(E)
            # bfloat16 (MOJOLEARN_DTYPE_BF16, where the array's dtypes mask has it): the caller's BFloat16 elements as
            # they are (2 bytes each), never converted here
            code = _DTYPE_BF16
        elseif E <: Dates.DateTime
            a = map(_ns, a)
            code = _DTYPE_DATETIME_NS
        elseif E <: Complex
            E === ComplexF32 || E === ComplexF64 || (a = convert(Array{ComplexF64}, a))
            code = eltype(a) === ComplexF32 ? _DTYPE_C64 : _DTYPE_C128
        else
            code = E === UInt8 ? _DTYPE_U8 : E === UInt32 ? _DTYPE_U32 : _DTYPE_I8
        end
        N = ndims(a)
        N > _RANK_MAX && throw(ArgumentError("$key: an array has at most $_RANK_MAX dimensions"))
        shape = Int64[size(a)...]
        N <= 1 && return (a isa Array ? a : collect(a), Int64(N), shape, code)
        N == 2 && return (a isa Matrix ? a : Matrix(a), Int64(2), shape, code | _LAYOUT_COLUMN_MAJOR)
        return (permutedims(a, N:-1:1), Int64(N), shape, code)
    end
    if a isa Real
        T = _elt(typeof(a))
        return (T[a], Int64(0), Int64[], _code(T))
    elseif a isa AbstractVector{<:Real}
        v = _vector_arg(a, key, (Float32, Float64, Int32, Int64), _elt(eltype(a)))
        return (v.data, Int64(1), Int64[v.rows], v.dtype)
    elseif a isa AbstractVector && !isempty(a) && all(e -> e isa _TextLabel, a)
        # ABI 10 (decision (c)): an array of LABELS as text (a metric's y_true / y_pred on str labels): rank 1, the
        # values back to back, each NUL-ended (the TEXT y form, one packing copy)
        t = _text_labels_arg(a)
        return (t.data, Int64(1), Int64[t.rows], _DTYPE_TEXT)
    elseif a isa AbstractMatrix{<:Real}
        x = _matrix_arg(a, key)
        return (x.data, Int64(2), Int64[x.rows, x.cols], x.dtype)
    elseif a isa AbstractArray{<:Real}
        N = ndims(a)
        N > _RANK_MAX && throw(ArgumentError("$key: an array has at most $_RANK_MAX dimensions"))
        T = _elt(eltype(a))
        shape = Int64[size(a)...]
        if a isa PermutedDimsArray && eltype(a) === T && parent(a) isa Array &&
           typeof(a).parameters[3] == Tuple(N:-1:1)
            return (parent(a), Int64(N), shape, _code(T))
        end
        return (permutedims(convert(Array{T}, a), N:-1:1), Int64(N), shape, _code(T))
    end
    throw(ArgumentError("$key: an array argument is a number, an array of real numbers or a vector of text labels; " *
                        "got $(typeof(a))"))
end

# The Julia array of an output of `rank` and `shape` (dtype code): rank <= 2 column-major (the core writes it so);
# above 2, its row-major memory as an Array of the reversed extents, returned as a PermutedDimsArray view (no copy).
const _IO_DTYPES = (_DTYPE_F32, _DTYPE_F64, _DTYPE_I32, _DTYPE_I64, _DTYPE_U8, _DTYPE_U32, _DTYPE_I8, _DTYPE_C64,
                    _DTYPE_C128)

# The Julia eltype of a function output / RESULT field of dtype `code` (the four reals, and lane W2-GEN's U8, U32, I8,
# C64, C128; a DATETIME_NS field is its Int64 nanoseconds).
function _io_type(code::Integer)
    code == _DTYPE_U8 && return UInt8
    code == _DTYPE_U32 && return UInt32
    code == _DTYPE_I8 && return Int8
    code == _DTYPE_C64 && return ComplexF32
    code == _DTYPE_C128 && return ComplexF64
    code == _DTYPE_DATETIME_NS && return Int64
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

# The caller's out= array as the dst of an output (lane W2-GEN, feature 7): written in place, never copied, so it must
# be what the core writes: a Vector (rank 0 / 1) or a Matrix (rank 2, column-major) of the output's element type and
# extents; a rank above 2 is a PermutedDimsArray(A, (N, ..., 1)) over a dense Array of the reversed extents. Any other
# is refused in words (a copy back would not be in place).
function _out_dst(A, code::Integer, rank::Integer, shape::AbstractVector{Int64}, name::AbstractString)
    T = _io_type(code)
    ok = eltype(A) === T && if rank <= 1
        A isa Vector && length(A) == (rank == 0 ? 1 : shape[1])
    elseif rank == 2
        A isa Matrix && size(A) == (shape[1], shape[2])
    else
        A isa PermutedDimsArray && parent(A) isa Array && collect(size(A)) == shape[1:rank] &&
            typeof(A).parameters[3] == Tuple(rank:-1:1)
    end
    ok || throw(ArgumentError("out (the output $name) must be an array of eltype $T and size $(Tuple(shape[1:rank])) " *
                              "that the core writes in place: a Vector, a Matrix, or for rank above 2 a " *
                              "PermutedDimsArray over an Array of the reversed size"))
    rank > 2 && return (parent(A), Int64(code))
    return (A, rank == 2 ? Int64(code) | _LAYOUT_COLUMN_MAJOR : Int64(code))
end

# ONE CALL of a function: its arrays (nothing or not given: an absent optional one, Python's None), its values (not
# given: the core's default; nothing: None), `extra` (names it has no keyword for: the core refuses them in Python's
# words). Returns its one
# output, or a NamedTuple of its outputs by name (an output absent for these values is nothing).
function _function_call(f::_Function, arrays::NamedTuple, values::NamedTuple, extra)
    _usable(f)
    # lane W2-GEN (feature 7): an out= value (the manifest's "dst_of") is not a named value: the caller's array is that
    # output's dst (`_out_dst`), and the call returns it
    given_dst = Dict{String,Any}()
    if !isempty(f.dst_of)
        for (k, x) in pairs(values)
            (x === nothing || x isa _Unset) && continue
            haskey(f.dst_of, String(k)) && (given_dst[f.dst_of[String(k)]] = x)
        end
        values = NamedTuple{Tuple(k for k in keys(values) if !haskey(f.dst_of, String(k)))}(values)
    end
    v = _keywords(values, f.types, f.position_params)
    for (k, x) in pairs(extra)
        _pack!(v, String(k), x, "")
    end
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
                if item isa Pair
                    push_array!(key in f.named ? "$key.$(first(item))" : key, last(item))
                else
                    push_array!(key, item)
                end
            end
        else
            push_array!(key, a)
        end
    end
    no = length(f.out_names)
    sranks, sdtypes = zeros(Int64, no), zeros(Int64, no)
    sshapes = zeros(Int64, max(no, 1) * _RANK_MAX)
    dsts = Any[nothing for _ in 1:no]
    dranks, ddtypes = zeros(Int64, no), zeros(Int64, no)
    values_out = Vector{Float64}(undef, max(no, 1))
    result = Ref{Int64}(0)
    outputs = Vector{Any}(nothing, no)
    notes = Tuple{String,Int64}[]      # the RESULT's warnings (ABI 11), raised after the call, outside the lock
    # one call of a function at a time per process unless it is MOJOLEARN_GIL_FREE ("THREADS")
    _function_serially(f) do
        GC.@preserve akeys adata ashapes begin
            kp = Ptr{UInt8}[pointer(k) for k in akeys]
            dp = Ptr{Cvoid}[_data_ptr(d) for d in adata]
            sp = Ptr{Int64}[pointer(s) for s in ashapes]
            GC.@preserve kp dp sp sshapes begin _with_named(v) do n, keys, kinds, numbers, integers, texts, tuples, handles
                rc = ccall(_fp_function_outputs[], Int64,
                           (Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                            Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Ptr{Int64}},
                            Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                           f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, length(akeys), kp, aranks,
                           sp, sranks, sshapes, sdtypes)
                _check("function_outputs", rc)
                # an ARRAY output of rank 0 .. 8 whose size is known now: written by the core into its Julia array
                for k in 1:no
                    s = view(sshapes, (k - 1) * _RANK_MAX + 1:k * _RANK_MAX)
                    # (rank -1: an ENTRY-MADE output, shaped by the entry and kept in the RESULT; a per-item output's
                    # dtype -1: its items are RESULT fields)
                    if f.out_kinds[k] == _OUTPUT_KIND_ARRAY && sranks[k] >= 0 && sdtypes[k] in _IO_DTYPES &&
                       all(>=(0), s[1:sranks[k]])
                        given = get(given_dst, f.out_names[k], nothing)
                        dsts[k], ddtypes[k] = given === nothing ? _function_dst(sdtypes[k], sranks[k], s) :
                                              _out_dst(given, sdtypes[k], sranks[k], s, f.out_names[k])
                        dranks[k] = sranks[k]
                    end
                end
                op = Ptr{Cvoid}[_data_ptr(d) for d in dsts]
                shp = Ptr{Int64}[pointer(sshapes, (k - 1) * _RANK_MAX + 1) for k in 1:no]
                GC.@preserve dsts op shp begin
                    rc = ccall(_fp_function_call[], Int64,
                               (Int64, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{UInt8}},
                                Ptr{Ptr{Float64}}, Ptr{Ptr{Int64}}, Int64, Ptr{Ptr{UInt8}}, Ptr{Ptr{Cvoid}}, Ptr{Int64},
                                Ptr{Ptr{Int64}}, Ptr{Int64}, Int64, Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Ptr{Int64}},
                                Ptr{Int64}, Ptr{Float64}, Int64, Ptr{Int64}),
                               f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, length(akeys), kp, dp,
                               aranks, sp, adtypes, no, op, dranks, shp, ddtypes, values_out, no, result)
                    _check("function_call", rc)
                end
            end end
        end
        try
            r = result[]
            # the RESULT's fields by name, once (ABI 11: an entry-made output, a per-item output's items, warnings)
            fields = r == 0 ? String[] : _result_names(r)
            r == 0 || append!(notes, _result_notices(r))
            scalar = 0
            for k in 1:no
                name = f.out_names[k]
                if f.out_kinds[k] == _OUTPUT_KIND_SCALAR
                    scalar += 1
                    sdtypes[k] >= 0 && (outputs[k] = values_out[scalar])
                elseif dsts[k] !== nothing
                    given = get(given_dst, name, nothing)
                    outputs[k] = given !== nothing ? given : _function_value(dsts[k], sranks[k])
                elseif name in fields
                    # kept in the RESULT (a data-sized or entry-made output); an output absent for these values has no
                    # field and stays nothing
                    outputs[k] = _result_field(r, name)
                elseif !isempty(f.lists)
                    # an ARRAY LIST's per-item output: a Vector of its items' arrays, in the list's order
                    items = _per_item_fields(fields, f.lists, name)
                    isempty(items) || (outputs[k] = Any[_result_field(r, x) for x in items])
                end
                # outputs of positions (the manifest's "positions"): from 1 (a caller's out= array is left as written)
                f.out_names[k] in f.positions && !haskey(given_dst, f.out_names[k]) && (outputs[k] = _from0(outputs[k]))
            end
        finally
            result[] != 0 && ccall(_fp_result_free[], Int64, (Int64,), result[])
        end
    end
    isempty(notes) || _emit_notices(notes)
    no == 1 && return outputs[1]
    return NamedTuple{Tuple(Symbol.(f.out_names))}(Tuple(outputs))
end

# Every field of a RESULT by name (mojolearn_result_count / _name): one field is its value, several a NamedTuple in the
# core's order. Once per call that keeps a result.
function _result_fields(r::Int64)
    names = _result_names(r)
    values = Any[_result_field(r, n) for n in names]
    length(values) == 1 && return values[1]
    return NamedTuple{Tuple(Symbol.(names))}(Tuple(values))
end

# ABI 12 (lane CORE-VERIFY): THE CORE VERIFY. mojolearn_verify_run over every lane (MOJOLEARN_VERIFY_ALL = -1, `flags`)
# or, with `coverage`, mojolearn_verify_coverage, under the process-wide lock (the verify makes, fits and frees states of
# kinds without MOJOLEARN_GIL_FREE and calls functions: "THREADS"); the RESULT's `fields` (the manifest's names, passed
# by the generated `verify()`) read once each into a Dict, the RESULT freed. The core compares and hashes; this reads.
function _verify_columns(coverage::Bool, flags::Int64, fields)
    r = Ref{Int64}(0)
    _locked(_PROCESS_LOCK) do
        if coverage
            _check("verify_coverage", ccall(_fp_verify_coverage[], Int64, (Ptr{Int64},), r))
        else
            _check("verify_run", ccall(_fp_verify_run[], Int64, (Int64, Int64, Ptr{Int64}), Int64(-1), flags, r))
        end
    end
    try
        return Dict{String,Any}(String(n) => _result_field(r[], String(n)) for n in fields)
    finally
        ccall(_fp_result_free[], Int64, (Int64,), r[])
    end
end

# The names of a RESULT's fields in the core's order, less its warning fields (`_NOTICE_FIELDS`: read by
# mojolearn_result_notice, never an output; a RESULT of one output and warnings is still that one output).
function _result_names(r::Int64)
    count = Ref{Int64}(0)
    _check("result_count", ccall(_fp_result_count[], Int64, (Int64, Ptr{Int64}), r, count))
    names = String[]
    for i in 0:count[]-1
        len = Ref{Int64}(0)
        _check("result_name", ccall(_fp_result_name[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), r, i,
                                    C_NULL, 0, len))
        buf = Vector{UInt8}(undef, len[] + 1)
        _check("result_name", ccall(_fp_result_name[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), r, i,
                                    buf, length(buf), len))
        name = String(resize!(buf, len[]))
        name in _NOTICE_FIELDS || push!(names, name)
    end
    return names
end

# THE ARRAY LIST's per-item fields of output `name` (capi/mojolearn_core.h: "<list>_<output>_<i>", i = 0, 1, ...), in
# item order, for each list argument of the function; empty when the output is not a per-item one.
function _per_item_fields(fields::Vector{String}, lists::Vector{String}, name::String)
    found = String[]
    for list in lists
        i = 0
        while (f = "$(list)_$(name)_$(i)") in fields
            push!(found, f)
            i += 1
        end
    end
    return found
end

# Values the core packs back to back, each NUL-ended (a TEXT field, attribute or item), as Strings (`buf` is taken).
_split_texts(buf::Vector{UInt8}) = String[String(t) for t in split(String(buf), '\0'; keepempty = true)][1:end-1]

# A field kept in a RESULT, copied once into its Julia array (rank <= 2 column-major; above, row-major memory viewed
# in its own extents).
function _result_field(result::Int64, name::String)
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
        return _split_texts(buf)
    end
    # (lane W2-GEN feature 10: a C64 / C128 / U8 / U32 / I8 field in its own Julia type; DATETIME_NS as Int64 ns)
    dtype[] == _DTYPE_NONE && return nothing
    code = dtype[] in _IO_DTYPES || dtype[] == _DTYPE_DATETIME_NS ? dtype[] : _DTYPE_F64
    r = rank[]
    extents = r == 0 ? Int64[] : r <= 2 ? (r == 1 ? Int64[rows[]] : Int64[rows[], max(cols[], 1)]) : shape[1:r]
    A, dst_dtype = _function_dst(code, r, extents)
    if length(A) > 0
        GC.@preserve A _check("result_get", ccall(_fp_result_get[], Int64,
                                                  (Int64, Cstring, Ptr{Cvoid}, Int64, Int64, Ptr{Int64}, Ptr{Int64},
                                                   Ptr{Int64}),
                                                  result, name, pointer(A), length(A) * sizeof(eltype(A)), dst_dtype,
                                                  rows, cols, dtype))
    end
    return _function_value(A, r)
end
