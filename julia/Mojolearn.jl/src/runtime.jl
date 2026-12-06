# SPDX-License-Identifier: Apache-2.0
#
# runtime.jl: THE JULIA ADAPTER'S RUNTIME over libmojolearn_core (capi/mojolearn_core.h, ABI 9; lane A-JULIA,
# 2026-12-06). The only hand-written Julia of the package besides src/Mojolearn.jl. Nothing here names an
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

# ---- the header's words this runtime uses (capi/mojolearn_core.h). The ABI version check at load refuses a library
# of any other layout, so these cannot drift silently; the words the manifest carries (value kinds, inputs, outputs,
# roles, list words) are generated into constants_generated.jl.

const _DTYPE_F32 = Int64(0)
const _DTYPE_F64 = Int64(1)
const _DTYPE_I32 = Int64(2)
const _DTYPE_I64 = Int64(3)
const _DTYPE_U8 = Int64(4)
const _DTYPE_TEXT = Int64(5)
const _LAYOUT_COLUMN_MAJOR = Int64(256)
const _CLASSES_LABELS = Int64(-1)
const _OP_PARTIAL_FIT = Int64(11)
const _BLOCK_BY_INDEX = Int64(1)
const _IMPORT_DONE = Int64(2)
const _CAN_NOTICES = Int64(134217728)
const _GIL_FREE = Int64(268435456)
const _OUTPUT_KIND_SCALAR = Int64(0)
const _OUTPUT_KIND_ARRAY = Int64(1)
const _RANK_MAX = 8
const _FAMILY_COUNT = 62                    # MOJOLEARN_FAMILY_COUNT: one adapter lock per family ("THREADS")
const _TEXT_FIRST = 64                      # a text entry's first buffer; a longer text costs one more call
const _DEVICE_GPU = Int64(0)
const _MODE_FAST = Int64(0)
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
const _fp_member_shape = Ref{Ptr{Cvoid}}(C_NULL)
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
const _fp_result_free = Ref{Ptr{Cvoid}}(C_NULL)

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
    :mojolearn_member_shape => _fp_member_shape,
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
    :mojolearn_result_free => _fp_result_free,
)

const _LIB = Ref{Ptr{Cvoid}}(C_NULL)
const _RUNTIME_LIBS = Ptr{Cvoid}[]
# the process this package was loaded in: a model carries it, so a model deserialized into another process (whose
# handle means nothing there) is refused in words instead of reaching the core's table
const _SESSION = Ref{UInt64}(0)
const _COLUMN = Ref((device = :cpu, vendor = :cpu, numeric_mode = :identical))
# THREADS (capi/mojolearn_core.h "THREADS", ABI 9 amended), entry by entry, and what this runtime does for each:
#   - schema and function-description reads (mojolearn_estimator_method / _attribute_info, mojolearn_function_find /
#     _describe / _output), the column, the last error: any thread, any time: no lock;
#   - CONSTRUCTION and FREE (mojolearn_estimator_new_with_handles, mojolearn_member_free): any thread at once (the
#     core's state table takes its own lock): no lock, so a finalizer frees at once and never waits;
#   - a call that NAMES A STATE of a kind without MOJOLEARN_GIL_FREE: one operation at a time per process for that
#     family: the family's lock (`_FAMILY_LOCKS`), held for each such call, once per public call (it also keeps one
#     state to one thread at a time). The core's device lock (one per GPU device, inside the core's entries) protects a
#     device's context, queues and resident caches only; the header keeps the family lock with the adapter, so it stays;
#   - ONE STATE FROM ONE THREAD AT A TIME (the header: "the caller's to prevent (a mutex per state handle in the
#     adapter)"): a call that names the state of a GIL_FREE kind holds the model's own lock (`state_lock`), once per
#     public call, so two tasks on one model wait for each other and different models run at once; close(model) takes
#     the same lock as a call (it waits for a call in flight); a finalizer takes none (it runs on an unreachable model);
#   - FUNCTIONS (mojolearn_function_call / _outputs): one call at a time per process unless the function's describe
#     flags carry MOJOLEARN_GIL_FREE (`_FUNCTION_SERIAL`);
#   - RESULT reads and frees: any thread (a result is read and freed by the call that made it);
#   - LEFT TO THE CALLER (documented): a nested model is not freed or fitted by another task while a construction reads
#     it (the header's words for a nested handle).
const _FAMILY_LOCKS = [ReentrantLock() for _ in 1:_FAMILY_COUNT]
const _SERIAL = ReentrantLock()             # a family number outside 0 .. _FAMILY_COUNT - 1 (none today)
const _FUNCTION_SERIAL = ReentrantLock()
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
end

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
_readings(::Type) = _NO_TYPES
_param_names(::Type) = ()
_attributes(::Type) = Dict{String,Tuple{Int64,Int64}}()
_attribute_names(::Type) = ()
_methods(::Type) = ()

_estimator_name(::Estimator{N}) where {N} = String(N)
@inline _gil_free(m::Estimator) = (m.mask & _GIL_FREE) != 0
@inline _family_lock(family::Int64) = 0 <= family < _FAMILY_COUNT ? _FAMILY_LOCKS[family + 1] : _SERIAL

@inline function _locked(f, lk::ReentrantLock)
    lock(lk)
    try
        return f()
    finally
        unlock(lk)
    end
end

# A call that names the model's state: under its family's lock, or, for a MOJOLEARN_GIL_FREE kind, under the model's
# own lock (one state from one thread at a time; "THREADS").
@inline _serially(f, m::Estimator) = _locked(f, _gil_free(m) ? getfield(m, :state_lock) : _family_lock(m.family))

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
    texts::Vector{Union{Nothing,String}}
    tuples::Vector{Union{Nothing,Vector{Float64}}}
    handles::Vector{Union{Nothing,Vector{Int64}}}
    nested::Vector{AbstractEstimator}           # the models whose handles travel: kept alive through the call
end
_Named() = _Named(String[], Int64[], Float64[], Int64[], Union{Nothing,String}[], Union{Nothing,Vector{Float64}}[],
                  Union{Nothing,Vector{Int64}}[], AbstractEstimator[])

function _push!(v::_Named, key::String, kind::Integer; number::Float64 = 0.0, integer::Int64 = Int64(0),
                text::Union{Nothing,String} = nothing, tuple::Union{Nothing,Vector{Float64}} = nothing,
                handles::Union{Nothing,Vector{Int64}} = nothing)
    occursin('\0', key) && throw(ArgumentError("a parameter name holds a NUL character"))
    # every text travels as a NUL-terminated C string (a TEXT value, a dict's or an estimator list's joined names): a
    # NUL inside would cut it short without a word
    text !== nothing && occursin('\0', text) && throw(ArgumentError("$key holds a NUL character"))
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
    elseif x isa Bool
        _push!(v, key, _VALUE.bool; number = x ? 1.0 : 0.0, integer = Int64(x))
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
    elseif x isa AbstractMatrix{<:Real}
        # an ARRAY: its elements row-major (the C form), its column count; one copy, once per call
        r, c = size(x)
        t = Vector{Float64}(undef, r * c)
        for i in 1:r, j in 1:c
            t[(i - 1) * c + j] = Float64(x[i, j])
        end
        _push!(v, key, _VALUE.array; number = Float64(c), integer = Int64(r * c), tuple = t)
    elseif x isa AbstractVector{<:Real}
        # a Vector is an array where the parameter takes one, else a list of numbers
        t = Vector{Float64}(x)
        kind = "array" in split(vtype, '|') ? _VALUE.array : _VALUE.list
        _push!(v, key, kind; number = 0.0, integer = Int64(length(t)), tuple = t)
    elseif x isa AbstractDict || x isa NamedTuple
        _pack_dict!(v, key, x)
    else
        throw(ArgumentError("$key: a $(typeof(x)) is not a value the core takes (a number, a string or Symbol, " *
                            "true / false, `nothing` for None, a Tuple or Vector of numbers, a numeric Matrix, a Dict " *
                            "of numbers, a model, or a Vector of models)"))
    end
    return v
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
            tuples[i] = u === nothing ? Ptr{Float64}(C_NULL) : pointer(u)
            h = vh[i]
            handles[i] = h === nothing ? Ptr{Int64}(C_NULL) : pointer(h)
        end
        return f(Int64(n), keys, v.kinds, v.numbers, v.integers, texts, tuples, handles)
    end
end

# The named values of keywords: a value not given (`_UNSET`) is not sent; `nothing` is sent as None.
function _keywords(kwargs, types::Dict{String,String})
    v = _Named()
    for (k, x) in pairs(kwargs)
        x isa _Unset || _pack!(v, String(k), x, get(types, String(k), ""))
    end
    return v
end

# ---- construction

# A new state of estimator N from the given values (keywords not given are not sent: the core's defaults hold;
# `nothing` is None; `extra`: names the constructor has no keyword for, passed on so the core refuses them in
# Python's words).
function _construct(::Type{Estimator{N}}, given::NamedTuple, extra) where {N}
    name = String(N)
    types = _param_types(Estimator{N})
    readings = _readings(Estimator{N})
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
            _pack!(v, key, x, get(types, key, ""))
        end
    end
    for (k, x) in pairs(extra)
        push!(params, Symbol(k) => x)
        _pack!(v, String(k), x, "")
    end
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
    m = Estimator{N}(state[], family[], Int64(0), _SESSION[], params, Int64(-1), false, false, nothing, ReentrantLock())
    finalizer(_finalize, m)                 # from here the state is freed once, whatever follows
    _read_mask!(m)
    isempty(grids) || _grids!(m, grids)
    return m
end

# The kind's capability mask names the state and is not a schema read, and the kind's GIL_FREE bit is what is being
# read: under the family's lock (once per construction and set_params!).
function _read_mask!(m::Estimator)
    mask = Ref{Int64}(0)
    _locked(_family_lock(m.family)) do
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
    for (key, g) in grids
        dicts = g isa AbstractDict ? (g,) : g
        for (d, dict) in enumerate(dicts)
            dict isa AbstractDict || throw(ArgumentError("$key: a grid is a Dict of candidate vectors, or a Vector of them"))
            for (k, candidates) in pairs(dict)
                ks = String(k)
                (candidates isa AbstractString || !(candidates isa Union{AbstractVector,Tuple})) &&
                    throw(ArgumentError("$key: the candidates of $ks are a Vector or a Tuple"))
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
    return m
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
end
_Method(estimator, name, shape, types) =
    _Method(estimator, name, shape, types, 0, 0, 0, 0, -1, 0, -1, "mojolearn: the package is not loaded")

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

# The output size of a FIT OUTPUT (fit_predict!, fit_transform!): asked of an UNFITTED state with op = the fit's
# fit_output, as the header's protocol says (the member answers from its constructor words, else refuses in its
# words). A model not fitted yet is asked itself; a REFIT model is asked through an unfitted twin made by name from the
# model's values (`_remake`) and freed at once. The twin is needed: a fitted state's member answers from its last fit
# (a width that depended on that fit's X), and the header sizes a fit output on the unfitted state only. One
# construction per refit of a fit-output method; nothing for a first fit or any other method. (The cheaper form, the
# core answering the ask of a fitted state as its unfitted clone, is a SHARED NEED: mojolearn_estimator_clone.)
function _ask_fit_output(m::Estimator{N}, s::_Method, rows::Int64, features::Int64, targets::Int64) where {N}
    m.fitted || return _serially(() -> _ask_outputs(m.family, m.handle, s.fit_output, Int64(0), rows, features,
                                                    targets), m)
    made = AbstractEstimator[]
    twin = nothing
    try
        twin = _remake(Estimator{N}, m.params, made)
        return _serially(() -> _ask_outputs(twin.family, twin.handle, s.fit_output, Int64(0), rows, features,
                                            targets), twin)
    finally
        twin === nothing || close(twin)
        foreach(close, made)
    end
end

# A new unfitted state of estimator N made by name from `params` (a model's values: a refit's twin, a restore). A
# nested model among them is passed as it is while it is live in this process; one that was closed since (the core
# cloned its settings at the construction, so closing it was allowed) or that comes from another process (a
# deserialized SavedState) is made again from its own values for this construction (`made` collects those: the caller
# closes them once the construction returned, the core having cloned them).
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

# FIT by slot (fit!, fit_predict!, fit_transform!, partial_fit!): X, the y the method takes (labels or targets), the
# weights, the fit keywords; the training rows' output of fit_predict! / fit_transform! from the same call.
function _fit!(m::Estimator, s::_Method, X, y, w, kwargs)
    _usable(s)
    h = _live(m)
    xa = _matrix_arg(X, "X")
    ya = _NO_ARR
    classes = Int64(0)
    label_dtype = Int64(-1)
    y_matrix = false
    if y !== nothing && _has(s.inputs, _INPUT.y)
        if _has(s.inputs, _INPUT.y_codes)
            # the generator offers no method whose class codes the core does not take as labels (julia_template.py
            # julia_method_reason); a state restored from another schema could still answer one
            _has(s.inputs, _INPUT.y_labels) ||
                throw(MojolearnError(:NotImplementedError, "NotImplementedError: $(s.estimator).$(s.name) takes class " *
                                                           "codes, not labels, through the C library"))
            ya = _labels_arg(y)
            classes = _CLASSES_LABELS
            label_dtype = ya.dtype
        else
            ya, y_matrix = _target_arg(y)
        end
    end
    wa = w === nothing ? _NO_ARR : _weights_arg(w)
    kw = _keywords(kwargs, s.types)
    out = nothing
    oc = Int64(0)
    dst_dtype = Int64(0)
    if s.fit_output != 0
        # the training rows' output: sized by the core (the two-call protocol), never by a width guessed here
        orows, oc, said = _ask_fit_output(m, s, xa.rows, xa.cols, ya.cols)
        T = _out_type(s, label_dtype, said)
        out = _out_array(T, _out_vector(s, oc, y_matrix), orows, oc)
        dst_dtype = _code(T) | _LAYOUT_COLUMN_MAJOR
    end
    flags = s.op == _OP_PARTIAL_FIT ? _OP_PARTIAL_FIT : Int64(0)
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
    if s.op != _OP_PARTIAL_FIT || ya.data !== nothing
        m.label_dtype, m.y_matrix = label_dtype, y_matrix
        # classes_ of a fit on text labels, read ONCE here: every predict maps its class indices through it; only for
        # an estimator that HAS classes_ (lane W1C-GEN, audit-a2-r SN 1: HighlyVariableGenes takes text batches and
        # has no classes_, so the read would refuse its fit)
        m.text_classes = label_dtype == _DTYPE_TEXT && haskey(_attributes(typeof(m)), "classes_") ?
                         Vector{String}(attribute(m, "classes_")) : nothing
    end
    m.fitted = true
    _has(m.mask, _CAN_NOTICES) && _warn_notices(m)
    out === nothing && return m
    return s.role == _ROLE.class_codes && m.text_classes !== nothing ? _label_map(m.text_classes, out) : out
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
    for (text, cat) in found
        category = 1 <= cat <= length(_NOTICE_CATEGORIES) ? _NOTICE_CATEGORIES[cat] : :Warning
        @warn text category = category
    end
    return nothing
end

# ---- calls (predict, transform, predict_proba, score, ...)

# SCORE's y: a classifier's labels, numbers or text, to the core as labels (a label the fit did not see is a miss, the
# core's rule), or a regressor's targets. No y: none is sent and the core refuses a score that needs one in Python's
# words.
function _score_y(m::Estimator, s::_Method, y)
    _has(s.inputs, _INPUT.y_codes) && return _labels_arg(y)
    return first(_target_arg(y))
end

function _apply(m::Estimator, s::_Method, X, y, w, kwargs)
    _usable(s)
    h = _live(m)
    xa = _matrix_arg(X, "X")
    flags = s.query >= 0 ? s.query + 1 : Int64(0)
    kw = _keywords(kwargs, s.types)
    if s.output == _OUTPUT.scalar
        # a y the C method does not read (KMeans.score(X, y=None): Python ignores it) is not sent
        ya = y === nothing || !_has(s.inputs, _INPUT.y) ? _NO_ARR : _score_y(m, s, y)
        wa = w === nothing ? _NO_ARR : _weights_arg(w)
        value = Ref{Float64}(0.0)
        _call!(m, h, s, xa, ya, wa, kw, nothing, 0, 0, flags, value)
        return value[]
    end
    # THE TWO-CALL PROTOCOL: ask (this call's flags and X rows: a query method is sized by its schema rule, or refused
    # in words), allocate what the core answered, call
    orows, oc, said = _serially(() -> _ask_outputs(m.family, h, s.op, flags, xa.rows, xa.cols, Int64(0)), m)
    T = _out_type(s, m.label_dtype, said)
    out = _out_array(T, _out_vector(s, oc, m.y_matrix), orows, oc)
    _call!(m, h, s, xa, _NO_ARR, _NO_ARR, kw, out, oc, _code(T) | _LAYOUT_COLUMN_MAJOR, flags, nothing)
    return s.role == _ROLE.class_codes && m.text_classes !== nothing ? _label_map(m.text_classes, out) : out
end

# One member call: mojolearn_member_call, or mojolearn_member_call_named when keywords are given (the core checks
# them and refuses an unknown one in Python's words). `out`: the Julia array the core writes (nothing for SCORE).
function _call!(m, h, s, xa, ya, wa, kw::_Named, out, oc, dst_dtype, flags, value)
    xd, yd, wd = xa.data, ya.data, wa.data
    rows = out === nothing ? 0 : size(out, 1)      # the rows the core answered (the two-call protocol)
    vp = value === nothing ? Ptr{Float64}(C_NULL) : value
    _serially(m) do
        GC.@preserve xd yd wd out value begin
            if isempty(kw.keys)
                rc = ccall(_fp_member_call[], Int64,
                           (Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64,
                            Ptr{Cvoid}, Int64, Int64, Ptr{Cvoid}, Int64, Int64, Int64, Int64, Ptr{Float64}),
                           m.family, h, s.op, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols, ya.dtype,
                           _ptr(wa), wa.rows, wa.dtype, _data_ptr(out), rows, oc, dst_dtype, flags, vp)
                _check("call", rc)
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
                                   m.family, h, s.op, _ptr(xa), xa.rows, xa.cols, xa.dtype, _ptr(ya), ya.rows, ya.cols,
                                   ya.dtype, _ptr(wa), wa.rows, wa.dtype, n, keys, kinds, numbers, integers, texts,
                                   tuples, handles, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, ndst, dsts, ranks,
                                   shapes, dtypes, flags, vp, result)
                        _check("call_named", rc)
                    end end
                end
                # an offered method has one output written into `out`; a RESULT it kept would be freed here
                result[] != 0 && ccall(_fp_result_free[], Int64, (Int64,), result[])
            end
        end
    end
    return nothing
end

# ---- attributes by name

"""
    attribute(model, name)

The fitted attribute `name` (its Python name, a Symbol or a String) of a fitted model: a number (a scalar), a Vector
or a Matrix in the dtype the core keeps (an attribute presented as an integer, like `n_iter_`, as Int64), a Vector of
Strings (a text attribute), or a Vector of arrays (a list attribute such as an MLP's `coefs_`). `model.name` is the
same. The core refuses an unknown name in Python's words.
"""
attribute(m::Estimator, name::Symbol) = attribute(m, String(name))

function attribute(m::Estimator{N}, name::AbstractString) where {N}
    h = _live(m)
    est = String(N)
    entry = get(_attributes(Estimator{N}), name, nothing)
    return _serially(m) do
        rank, want = entry === nothing ? (_attribute_rank(est, name), Int64(-1)) : entry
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

# One attribute (item < 0) or one item of a list attribute, sized, then copied once by the core in Julia's layout.
# `rank` -1 (an item): a 1 x n item is a Vector, any other a Matrix.
function _read_attribute(m::Estimator, est::String, h::Int64, name::AbstractString, item::Integer, rank::Integer,
                         want::Integer)
    rows, cols, dtype = Ref{Int64}(0), Ref{Int64}(0), Ref{Int64}(0)
    _attribute_copy(est, h, name, item, C_NULL, 0, -1, rows, cols, dtype)
    r, c, d = rows[], cols[], dtype[]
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

scikit-learn's `set_params` before the fit: the given values replace or join the model's own and its native state is
made again from them (its constructor checks run again); the model keeps its identity. The core refuses a fitted
model and an unknown name in its words.
"""
function set_params!(m::Estimator{N}; kwargs...) where {N}
    h = _live(m)
    v = _keywords(kwargs, _param_types(Estimator{N}))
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
    end
    return _read_mask!(m)
end

"""
    get_params(model, name)
    get_params(model)

scikit-learn's `get_params()[name]`: the value the model was made with, else the parameter's default, as the core
keeps it (an int, a float, a Bool, a String, or `nothing` for None). A value the C library answers by its count only (a tuple,
an array, a dict, a model) is the one the model was given. `get_params(model)`: every parameter, by name.
"""
function get_params(m::Estimator, key::Union{Symbol,AbstractString})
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
    kind[] == _VALUE.int && return integer[]
    kind[] == _VALUE.float && return number[]
    kind[] == _VALUE.bool && return number[] != 0
    kind[] == _VALUE.str && return String(resize!(buf, len[]))
    kind[] == _VALUE.None && return nothing
    i = findfirst(p -> String(first(p)) == k, m.params)
    i === nothing || return last(m.params[i])
    throw(MojolearnError(:NotImplementedError, "NotImplementedError: get_params: $k holds a value of $(integer[]) " *
                                               "elements, which the C library answers by its count only"))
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
function fitted_digest(m::Estimator)
    h = _live(m)
    buf = Vector{UInt8}(undef, 65)
    len = Ref{Int64}(0)
    _serially(m) do
        rc = ccall(_fp_member_digest[], Int64, (Int64, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), m.family, h, buf, 65, len)
        _check("member_digest", rc)
    end
    return String(resize!(buf, len[]))
end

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

_elem(dtype::Integer) = dtype == _DTYPE_F64 || dtype == _DTYPE_I64 ? 8 : dtype == _DTYPE_U8 ? 1 : 4

"""
    save_state(model) -> SavedState

Every fitted block of the model's native state, exported by the core (`mojolearn_member_export`), with the values the
model was made with: plain Julia data that outlives the process.
"""
function save_state(m::Estimator{N}) where {N}
    h = _live(m)
    blocks = Tuple{Int64,Int64,Int64,Int64,Vector{UInt8}}[]
    classes = Ref{Int64}(0)
    _serially(m) do
        f, o = Ref{Int64}(0), Ref{Int64}(0)
        _check("member_shape", ccall(_fp_member_shape[], Int64, (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                                     m.family, h, f, o, classes))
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
    return SavedState(String(N), copy(m.params), _ABI_VERSION, SCHEMA_HASH, classes[], blocks, labels, m.label_dtype,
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
end
_Function(path, types) = _Function(path, types, -1, String[], Int64[], false, "mojolearn: the package is not loaded")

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

@inline _function_serially(g, f::_Function) = f.gil_free ? g() : _locked(g, _FUNCTION_SERIAL)

# One array of a function as the core takes it: (data, rank, shape, dtype). A number is rank 0; a vector rank 1; a
# matrix rank 2 by the copy rule above (column-major as it is); an array of rank above 2 is ROW-MAJOR for the core: a
# PermutedDimsArray(A, (N, ..., 1)) over a dense Array of an accepted eltype is passed as its parent, any other is
# copied once (permutedims). Other eltypes are copied once into Float64 (Int64 for integers).
function _function_array(a, key::AbstractString)
    _elt(T) = T <: _CoreReal ? T : T <: Integer ? Int64 : Float64
    if a isa Real
        T = _elt(typeof(a))
        return (T[a], Int64(0), Int64[], _code(T))
    elseif a isa AbstractVector{<:Real}
        v = _vector_arg(a, key, (Float32, Float64, Int32, Int64), _elt(eltype(a)))
        return (v.data, Int64(1), Int64[v.rows], v.dtype)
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
    throw(ArgumentError("$key: an array argument is a number or an array of real numbers; got $(typeof(a))"))
end

# The Julia array of an output of `rank` and `shape` (dtype code): rank <= 2 column-major (the core writes it so);
# above 2, its row-major memory as an Array of the reversed extents, returned as a PermutedDimsArray view (no copy).
function _function_dst(code::Integer, rank::Integer, shape::AbstractVector{Int64})
    T = _type(code)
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

# ONE CALL of a function: its arrays (nothing or not given: an absent optional one, Python's None), its values (not
# given: the core's default; nothing: None), `extra` (names it has no keyword for: the core refuses them in Python's
# words). Returns its one
# output, or a NamedTuple of its outputs by name (an output absent for these values is nothing).
function _function_call(f::_Function, arrays::NamedTuple, values::NamedTuple, extra)
    _usable(f)
    v = _keywords(values, f.types)
    for (k, x) in pairs(extra)
        _pack!(v, String(k), x, "")
    end
    akeys, adata, aranks, ashapes, adtypes = String[], Any[], Int64[], Vector{Int64}[], Int64[]
    for (k, a) in pairs(arrays)
        (a === nothing || a isa _Unset) && continue
        data, rank, shape, dtype = _function_array(a, String(k))
        push!(akeys, String(k)); push!(adata, data); push!(aranks, rank); push!(ashapes, shape); push!(adtypes, dtype)
    end
    no = length(f.out_names)
    sranks, sdtypes = zeros(Int64, no), zeros(Int64, no)
    sshapes = zeros(Int64, max(no, 1) * _RANK_MAX)
    dsts = Any[nothing for _ in 1:no]
    dranks, ddtypes = zeros(Int64, no), zeros(Int64, no)
    values_out = Vector{Float64}(undef, max(no, 1))
    result = Ref{Int64}(0)
    outputs = Vector{Any}(nothing, no)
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
                    if f.out_kinds[k] == _OUTPUT_KIND_ARRAY && sdtypes[k] in (_DTYPE_F32, _DTYPE_F64, _DTYPE_I32,
                                                                              _DTYPE_I64) &&
                       all(>=(0), s[1:sranks[k]])
                        dsts[k], ddtypes[k] = _function_dst(sdtypes[k], sranks[k], s)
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
            scalar = 0
            for k in 1:no
                if f.out_kinds[k] == _OUTPUT_KIND_SCALAR
                    scalar += 1
                    sdtypes[k] >= 0 && (outputs[k] = values_out[scalar])
                elseif dsts[k] !== nothing
                    outputs[k] = _function_value(dsts[k], sranks[k])
                elseif sdtypes[k] >= 0 && result[] != 0
                    outputs[k] = _result_field(result[], f.out_names[k])
                end
            end
        finally
            result[] != 0 && ccall(_fp_result_free[], Int64, (Int64,), result[])
        end
    end
    no == 1 && return outputs[1]
    return NamedTuple{Tuple(Symbol.(f.out_names))}(Tuple(outputs))
end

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
    code = dtype[] in (_DTYPE_F32, _DTYPE_F64, _DTYPE_I32, _DTYPE_I64) ? dtype[] : _DTYPE_F64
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
