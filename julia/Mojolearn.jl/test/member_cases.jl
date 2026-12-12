# SPDX-License-Identifier: Apache-2.0
#
# THE MEMBER CASE INTERPRETER of the Julia runner (lane mrun-g2, 2026-12-09; case form version 2: lane mrun2-g2; the
# form: docs/plans/CONFORMANCE_MEMBER_CASES.md sections 1-5 and 8; the records: tools/ops/conformance_cases.py
# `member_records`; the reference: src/capi/tests/member_cases_run.h, whose function each function below names in
# brackets). Included by testsets.jl (which runtests.jl includes) after its helpers (_RECORDS, COLUMN, case_value, rowmajor, function_slot, _served,
# _NUMBER_WORDS).
#
# Each M record of the case file is ONE CASE: make the case's estimator by name through the package's own constructor
# (`Estimator{:Name}(; construct...)`), then each call in order through the PUBLIC API: the method's Julia function
# (`fit!`, `predict`, `forward`, ...), `attribute`, `save_model` / `model_format` / `load_model`, `clone_model`,
# `set_params!`, `fitted_digest`, `training_digest`, a public function (`_function_call` of its generated slot, what
# every generated function file calls), a handle attribute's models (`_state_attribute`, what `attribute` calls for a
# state attribute) and get_params()[key] read as the core answers it (`_get_param`: kind, number, integer, handle,
# text). A call's inputs are literal (the record's values and arrays, row-major; version 2: estimator lists, dicts,
# array values, values read from earlier outputs, arrays as IEEE words or from a fill rule or reshaped) or named
# earlier results ("$k": a state; "$k.field": an output, passed as the adapter answered it). After the call, the
# refusal that applies on this library's column (exact text, prefix, substring, a text lacking a substring, or any;
# version 2: every phrase of a list; or_served lets the call be served) or else every expectation that applies, with
# the C runner's meanings (section 5 and 8.4: selections at / row / col, apply, relations to another output's view).
# There is NO per-case code.
#
# VERSION 2 WORDS: a record lists the version-2 words its case uses ("words"); this runner FAILS a case naming a word
# it does not know (MC_WORDS, never passed by ignoring a key) and SKIPS one naming a word Julia cannot run
# (MC_WORDS_CANNOT, with the reason).
#
# What Julia cannot run is SKIPPED with the case's name and the reason (never passed): an estimator or a method the
# package does not offer (no constructor / no function of that name: a call by an unknown name cannot be written), a
# public function the package does not offer, an array of dtype BF16 on a Julia before 1.11 (no Core.BFloat16; lane
# final-adapt: on 1.11 and later it is passed as a BFloat16 array). (Lane thin9-g2: a framework make is run, through
# `from_framework`; MC_WORDS_CANNOT is empty. Lane del-g2: a classes count goes as the "__classes__" keyword.)
#
# Positions: a Julia state counts from 1 (mojolearn_estimator_index_base 1). A value of a keyword the method, the
# function or the constructor marks a position is sent from 1 (+1 to each value >= 0; -1, the core's none, as it is),
# as the function cases do; an expectation the record marks `"positions": true` is compared from 1 the same way: its
# values, in_set, not_in and partition (lane cases2's note).
#
# OWNERSHIP: every state a case makes (its make, a load, a clone, a make call, a handle attribute's models, a state
# taken from an output) is closed at the case's end (`close`, idempotent; the collector would free it later otherwise),
# as mc_case_free frees them; every input array is a Julia array the case's slots and locals keep alive to its end.
#
# Serial by nature: one case at a time in one process (the cases share one library load and its process state; a case
# is a handful of small calls), as the C runner.

using Mojolearn: fitted_digest, training_digest, save_model, load_model, model_format, clone_model, set_params!,
                 attribute, MojolearnTensor, get_params, save_state, restore_state, SavedState

# a call this runner cannot make in Julia: the case is SKIPPED with `why`
struct McSkip <: Exception
    why::String
end
# a record this runner cannot read (MC_BROKEN): the case FAILS naming the call, never read as the library's refusal
struct McBroken <: Exception
    why::String
end
Base.showerror(io::IO, e::McBroken) = print(io, e.why)

struct McState            # a state of the case: the model and its class name
    model::Any
    cls::String
end
struct McAnswer           # a method's answer as the adapter returns it: one value, or a NamedTuple of named outputs
    value::Any
end
struct McFields           # an attribute ("<name>"), a digest ("digest"), a save ("format", "length"; its bytes), get_param's
    names::Vector{String}
    values::Vector{Any}
    bytes::Union{Nothing,Vector{UInt8}}
    cls::String
end
struct McResult           # version 2 `result`: a handle attribute's RESULT (its handles and "family") and its models
    value::NamedTuple
    models::Vector{Any}
end

mutable struct McCase
    lane::String
    name::String
    call::Int                 # the call being run (-1: the case's make)
    op::String
    slots::Dict{String,Any}
    fails::Vector{String}
    owned::Vector{Any}        # models the case owns outside its slots (a RESULT's models not taken), closed at its end
end

# [mc_word_known] the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS), and the ones
# Julia cannot run (the case is SKIPPED with the reason)
const MC_WORDS = Set(["ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill",
                      "reshape", "function", "result", "states", "training_digest", "get_param", "ctor", "make_only",
                      "at", "row", "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in",
                      "less_than", "at_most", "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply",
                      "ref_scale", "ref_shift", "ref_plus", "ref_minus", "case_dir_expect", "or_served",
                      "contains_all", "hex", "framework",
                      # lane adopt-jl-lean (core-forms-ADOPT.md RUNNERS): the words of
                      # src/capi/tests/member_cases_core_forms.json, each through the package's adopted path
                      # (`mc_call`): present (attribute), get_params (get_params(model)), closed (a closed model's
                      # refusal), items_refuse (the core's items refusal), state_save / state_load (save_state /
                      # restore_state, the blob's class by mojolearn_state_class), attribute_cm (attribute: Julia's
                      # read IS column-major) and named_fit (the fit's RESULT with its "@result_class")
                      "present", "get_params", "closed", "items_refuse", "state_save", "state_load",
                      "attribute_cm", "named_fit"])
# (lane thin9-g2: "framework" left this table: the package's `from_framework` makes it)
# (lane adopt-jl-lean: the eight core-forms words left this table; nothing is pending)
const MC_WORDS_CANNOT = Dict{String,String}()

# [mc_fail]
function mc_fail(c::McCase, msg::AbstractString)
    head = c.call < 0 ? "member case $(c.lane).$(c.name) (the make)" :
                        "member case $(c.lane).$(c.name) call $(c.call) ($(c.op))"
    push!(c.fails, "$head: $msg")
    return nothing
end

# ([mc_column_matches] is `mc_column` in testsets.jl, beside COLUMN: the function cases read it too, before this file)

# [mc_case_dir, mc_text]: {case_dir} is $MOJOLEARN_CASE_DIR, else build/capi (relative to the repository root, where
# the cases are replayed)
mc_case_dir() = (d = get(ENV, "MOJOLEARN_CASE_DIR", ""); isempty(d) ? "build/capi" : d)
mc_text(s) = s isa AbstractString ? replace(String(s), "{case_dir}" => mc_case_dir()) : s

# a number of the record (an integer, a float, or the words "inf" / "-inf" / "nan") as Float64
mc_num(x) = _case_num(x)  # (wave 2: the one number reader of testsets.jl, inf / -inf / nan words included)

# a position value sent from 1 (Julia's base): +1 on each value >= 0, -1 (the core's none) as it is
mc_base1(v::Integer) = v >= 0 ? v + 1 : v
mc_base1(v::Bool) = v
mc_base1(v::AbstractFloat) = v >= 0 ? v + 1 : v
mc_base1(v::AbstractArray) = map(mc_base1, v)
mc_base1(v::Tuple) = map(mc_base1, v)
mc_base1(v) = v

# ---- reading an output: the adapter's answer as data [mc_field, mc_element, mc_word]

const MC_DTYPE_WORDS = Dict{Type,String}(Float32 => "F32", Float64 => "F64", Int32 => "I32", Int64 => "I64",
                                         UInt8 => "U8", UInt32 => "U32", Int8 => "I8", ComplexF32 => "C64",
                                         ComplexF64 => "C128", Bool => "BOOL", Float16 => "F16", Int16 => "I16",
                                         UInt16 => "U16", UInt64 => "U64")

# one output read as data: its dtype word, extents, elements as float64 in the core's row-major order (a complex
# element its (re, im) parts), each element's stored word (version 2 `bits`: its bytes as an unsigned integer, `size`
# bytes; a complex element's parts), its texts (a TEXT output), and the value itself (an input of a later call)
struct McField
    dtype::String
    shape::Vector{Int}
    values::Vector{Float64}
    texts::Union{Nothing,Vector{String}}
    raw::Any
    words::Vector{UInt64}
    size::Int
end
McField(dtype, shape, values, texts, raw) = McField(dtype, shape, values, texts, raw, UInt64[], 0)

mc_flat(x::AbstractArray) = ndims(x) <= 1 ? vec(collect(x)) : vec(permutedims(x, ndims(x):-1:1))

# the stored word of one element (its bytes as an unsigned integer of its size) and that size
mc_bits_of(e::Complex) = (mc_bits_of(real(e))[1], mc_bits_of(imag(e))[1])
mc_bits_of(e::Bool) = (UInt64(e),)
mc_bits_of(e::Union{Float16,Int16,UInt16}) = (UInt64(reinterpret(UInt16, e)),)
mc_bits_of(e::Union{Float32,Int32,UInt32}) = (UInt64(reinterpret(UInt32, e)),)
mc_bits_of(e::Union{Float64,Int64,UInt64}) = (reinterpret(UInt64, e),)
mc_bits_of(e::Union{Int8,UInt8}) = (UInt64(reinterpret(UInt8, e)),)
mc_bits_of(e) = ()
mc_size_of(T::Type) = T <: Complex ? sizeof(T) ÷ 2 : (isbitstype(T) ? sizeof(T) : 0)

function mc_stored_words(flat::AbstractVector)
    out = UInt64[]
    for e in flat  # driver-loop: over a checked output's elements (a case's few, once per expectation)
        append!(out, mc_bits_of(e))
    end
    return out
end

function mc_field(x)
    x === nothing && return McField("NONE", Int[], Float64[], nothing, x)
    x isa AbstractString && return McField("TEXT", Int[], Float64[], String[x], x)
    # (version 2 `from` / `states`: a session tensor is its id, an I64, as the core answers it)
    x isa MojolearnTensor && return McField("I64", Int[], Float64[x.id], nothing, x, UInt64[reinterpret(UInt64, x.id)], 8)
    if x isa AbstractArray && !isempty(x) && all(e -> e isa MojolearnTensor, x)
        ids = Int64[e.id for e in mc_flat(x)]
        return McField("I64", collect(size(x)), Float64.(ids), nothing, x, UInt64[reinterpret(UInt64, i) for i in ids], 8)
    end
    # (wave 5, julia.log 16 member failures 'element 0 is outside its 0' / 'dtype Vector{Any}': a "list" container
    # attribute, fit_loop_ / Cs_ / classes_ of the core's list form, is read by the one nested reader as a tuple or a
    # Vector{Any} of numbers; its numbers are the elements, in the eltype they share, as the C runner reads the list)
    x isa Tuple && all(e -> e isa Number, x) && (x = collect(x))
    x isa AbstractArray && !isempty(x) && !isconcretetype(eltype(x)) && all(e -> e isa Number, x) && (x = identity.(x))
    if x isa Number
        return McField(get(MC_DTYPE_WORDS, typeof(x), string(typeof(x))), Int[], rowmajor(x), nothing, x,
                       mc_stored_words([x]), mc_size_of(typeof(x)))
    end
    if x isa AbstractArray{<:Number}
        return McField(get(MC_DTYPE_WORDS, eltype(x), string(eltype(x))), collect(size(x)), rowmajor(x), nothing, x,
                       mc_stored_words(mc_flat(x)), mc_size_of(eltype(x)))
    end
    if x isa AbstractArray && !isempty(x) && all(e -> e isa AbstractString, x)
        return McField("TEXT", collect(size(x)), Float64[], String[e for e in mc_flat(x)], x)
    end
    # (a model, a nested answer: no elements; an expectation of its data fails by its checks)
    return McField(string(typeof(x)), Int[], Float64[], nothing, x)
end

# the named outputs of an answer: a NamedTuple (several outputs, or a RESULT's fields), else nothing (one output)
mc_outputs(s::McAnswer) = s.value isa NamedTuple ? s.value : nothing
mc_outputs(s::McResult) = s.value
mc_outputs(s) = nothing

mc_is_index(p::AbstractString) = !isempty(p) && all(isdigit, p)

# a nested answer's item at `parts` (CONFORMANCE_MEMBER_CASES.md section 5, "Names of nested outputs"): each part keys a
# mapping or indexes a list / tuple of values (0-based; never an element of a numeric array). Some(item), or nothing.
function mc_walk(v, parts)
    for p in parts  # small-loop(a dotted name's few parts)
        if v isa AbstractDict
            k = haskey(v, p) ? p : haskey(v, String(p)) ? String(p) : haskey(v, Symbol(p)) ? Symbol(p) : nothing
            k === nothing && return nothing
            v = v[k]
        elseif v isa NamedTuple
            haskey(v, Symbol(p)) || return nothing
            v = getproperty(v, Symbol(p))
        elseif (v isa Tuple || (v isa AbstractVector && !(v isa AbstractArray{<:Number}))) && mc_is_index(p)
            i = parse(Int, p) + 1
            i <= length(v) || return nothing
            v = v[i]
        else
            return nothing
        end
    end
    return Some(v)
end

# [mc_read, mc_read_quiet] output `name` of slot `s` ("" its one output): a McField, or nothing with the reason recorded
# (`quiet`: nothing recorded, the `absent` check). A method's answer of several outputs is a NamedTuple (by name); an
# answer of one output is that output ("", its manifest name and "value" read it, as the C runner's one public field
# and its *value). An output the adapter answers as `nothing` is absent (the runtime's @present: never answered).
function mc_read(c::McCase, s, name::AbstractString; quiet::Bool = false)
    fail(msg) = quiet ? nothing : mc_fail(c, msg)
    if s isa McAnswer || s isa McResult
        v = mc_outputs(s)
        parts = split(name, '.')
        if v !== nothing
            if isempty(name)
                length(v) == 1 && return v[1] === nothing ? fail("the call answers no output") : mc_field(v[1])
                return fail("the call answers $(length(v)) outputs ($(join(keys(v), ", "))): the expectation names one (of)")
            end
            haskey(v, Symbol(name)) && getproperty(v, Symbol(name)) !== nothing &&
                return mc_field(getproperty(v, Symbol(name)))
            # a dotted name ("<output>.<j>"): the output's nested items (CONFORMANCE_MEMBER_CASES.md section 5)
            if length(parts) > 1 && haskey(v, Symbol(parts[1]))
                w = mc_walk(getproperty(v, Symbol(parts[1])), parts[2:end])
                w === nothing || return mc_field(something(w))
            end
            if name == "value"
                # mc_read's "else the call's scalar" (member_cases_run.h:426, the C call's *value): the one scalar output
                # of several (lane w14-core: Sequential.loss_and_grads answers loss and grads; "value" is its loss)
                scalars = [x for x in values(v) if x isa Real]
                length(scalars) == 1 && return mc_field(scalars[1])
            end
            return fail("no output $name (the call answers $(join(keys(v), ", ")))")
        end
        s.value === nothing && return fail("the call answers no output $(isempty(name) ? "(its one)" : name)")
        if length(parts) > 1 || mc_is_index(name)
            # one output answered as itself: "<output>.<j>" walks from its items; "<j>..." (a RESULT read of one
            # value: an attribute's list, `result`) from its root
            w = mc_walk(s.value, mc_is_index(parts[1]) ? parts : parts[2:end])
            w === nothing || return mc_field(something(w))
        end
        return mc_field(s.value)
    elseif s isa McFields
        i = isempty(name) ? 1 : findfirst(==(name), s.names)
        i === nothing || isempty(s.values) || return mc_field(s.values[i])
    end
    return fail("the call holds no output $(isempty(name) ? "(its one)" : name)")
end

# [mc_read_ref] "$k" or "$k.field" of an earlier call
function mc_read_ref(c::McCase, ref::AbstractString)
    dot = findfirst('.', ref)
    head = dot === nothing ? ref : ref[1:prevind(ref, dot)]
    s = get(c.slots, head, nothing)
    s === nothing && return mc_fail(c, "$ref: no earlier result $head (refused, or never made)")
    return mc_read(c, s, dot === nothing ? "" : ref[nextind(ref, dot):end])
end

# ---- inputs: values, arrays [mc_values_h, mc_construct, mc_arrays]

# a state of the case named `ref`, or a McBroken
function mc_state_of(c::McCase, ref, what)
    s = get(c.slots, ref, nothing)
    s isa McState || throw(McBroken("$what: $ref is no state of this case"))
    return s.model
end

# version 2 `refs` [mc_ref_handles, mc_joined]: an estimator list as Julia holds one (`_estimator_list`): its models and
# the words "drop" / "passthrough", each name => item when the list is named
function mc_refs(c::McCase, refs, names, what)
    items = Any[r in ("drop", "passthrough") ? String(r) : mc_state_of(c, r, what) for r in refs]
    isempty(names) && return items
    return Any[String(n) => e for (n, e) in zip(names, items)]
end

# version 2 `dict` [mc_value_dict]: a Dict as Julia holds one: text keys (or numbers, numeric_keys) to numbers, a text
# value where dict_texts holds one
function mc_dict(v)
    keys_, numbers, texts = v["dict_keys"], v["dict_numbers"], v["dict_texts"]
    vals = Any[!isempty(t) ? String(t) : mc_num(x) for (x, t) in zip(numbers, texts)]
    if get(v, "numeric_keys", false) === true
        return Dict{Float64,Any}(parse(Float64, String(k)) => e for (k, e) in zip(keys_, vals))
    end
    all(e -> e isa Float64, vals) && return Dict{String,Float64}(String(k) => e for (k, e) in zip(keys_, vals))
    return Dict{String,Any}(String(k) => e for (k, e) in zip(keys_, vals))
end

# version 2 `array_value`: MOJOLEARN_VALUE_ARRAY's row-major elements as a Julia Matrix (cols > 0) or Vector (cols 0)
function mc_array_value(tuple, cols::Integer)
    data = Float64[mc_num(x) for x in tuple]
    cols == 0 && return data
    return permutedims(reshape(data, Int(cols), length(data) ÷ Int(cols)))
end

# version 2 `from`: a value read from an earlier output (int / float: its first element; integers: its elements as
# Int64; tensors: the session tensors, as the adapter answered them, else by their ids)
function mc_from(c::McCase, v)
    ref, kind = String(v["from"]), v["kind"]
    f = mc_read_ref(c, ref)
    f === nothing && throw(McBroken("value $(v["key"]): $ref cannot be read"))
    if kind == "tensors"
        f.raw isa MojolearnTensor && return MojolearnTensor[f.raw]
        f.raw isa AbstractArray && all(e -> e isa MojolearnTensor, f.raw) && return MojolearnTensor[e for e in f.raw]
        return MojolearnTensor[MojolearnTensor(nothing, Int64(x)) for x in f.values]
    end
    # (an int64 output read as its exact words [mc_word], never through a double)
    ints = f.dtype == "I64" && f.size == 8 ? Int64[reinterpret(Int64, u) for u in f.words] :
           Int64[trunc(Int64, x) for x in f.values]
    kind == "integers" && return ints
    isempty(f.values) && throw(McBroken("value $(v["key"]): $ref holds no element"))
    return kind == "int" ? ints[1] : f.values[1]
end

# [mc_values_h] the record's values (normalized: key, kind, number, integer, text, tuple, texts, integers, ref; version
# 2: refs / names, dict_*, cols, from) as keyword pairs; `positions` the keys the method marks positions (sent from 1)
function mc_values(c::McCase, list, positions = String[])
    out = Pair{Symbol,Any}[]
    for v in list
        key, kind = String(v["key"]), v["kind"]
        if get(v, "from", nothing) isa AbstractString
            value = mc_from(c, v)
            push!(out, Symbol(key) => (key in positions ? mc_base1(value) : value))
            continue
        end
        if kind == "estimator"
            push!(out, Symbol(key) => mc_state_of(c, v["ref"], "value $key"))
            continue
        elseif kind == "estimators"
            push!(out, Symbol(key) => mc_refs(c, v["refs"], v["names"], "value $key"))
            continue
        end
        value = if kind == "int"
            Int64(v["integer"])
        elseif kind == "float"
            mc_num(v["number"])
        elseif kind == "bool"
            v["integer"] != 0
        elseif kind == "str"
            mc_text(v["text"])
        elseif kind == "None"
            nothing
        elseif kind == "numbers"
            Tuple(mc_num(x) for x in v["tuple"])
        elseif kind == "integers"
            Int64[x for x in v["integers"]]
        elseif kind == "texts"
            String[mc_text(t) for t in v["texts"]]
        elseif kind == "dict"
            mc_dict(v)
        elseif kind == "array"
            mc_array_value(v["tuple"], get(v, "cols", 0))
        else
            throw(McBroken("a value of kind $kind this runner does not know"))
        end
        push!(out, Symbol(key) => (key in positions ? mc_base1(value) : value))
    end
    return out
end

# [mc_construct] the construct values (the E records' form; version 2: estimator / estimators refs, dict, a 1-D array,
# integers, texts) as keyword pairs; `positions` the parameters the constructor marks positions (sent from 1)
function mc_construct(c::McCase, list, positions = String[])
    out = Pair{Symbol,Any}[]
    for e in (list === nothing ? Any[] : list)
        param, kind = String(e["param"]), e["kind"]
        value = if kind == "estimator"
            mc_state_of(c, e["ref"], "construct $param")
        elseif kind == "estimators"
            mc_refs(c, e["refs"], e["names"], "construct $param")
        elseif kind == "dict"
            mc_dict(e)
        else
            mc_text(case_value(kind, get(e, "value", nothing)))
        end
        push!(out, Symbol(param) => (param in positions ? mc_base1(value) : value))
    end
    return out
end

const MC_ARRAY_TYPES = Dict("F32" => Float32, "F64" => Float64, "I32" => Int32, "I64" => Int64, "U8" => UInt8,
                            "U32" => UInt32, "I8" => Int8, "BOOL" => Bool, "C64" => ComplexF32, "C128" => ComplexF64)

# row-major `data` of extents `shape` as the Julia array of that shape (rank 0 a 0-d array, rank 1 a vector, rank 2 a
# matrix, rank > 2 the row-major memory viewed in Julia's order, as the runtime describes it to the core)
function mc_shaped(data::AbstractVector, shape::Vector{Int})
    n = length(shape)
    n == 0 && return fill(data[1])
    n == 1 && return data
    n == 2 && return permutedims(reshape(data, shape[2], shape[1]))
    return PermutedDimsArray(reshape(data, reverse(shape)...), Tuple(n:-1:1))
end

# one element of a real or integer dtype from float64 d (a float dtype) or int64 w (an integer dtype) [mc_store]
mc_store(::Type{T}, d::Float64, w::Int64) where {T<:AbstractFloat} = T(d)
mc_store(::Type{Bool}, d::Float64, w::Int64) = (w % UInt8) != 0x00
mc_store(::Type{T}, d::Float64, w::Int64) where {T<:Integer} = w % T

# version 2 `bits` [mc_bits_bytes]: each word (2 x the part's byte size hexadecimal digits, most significant first) as
# the element's bytes
function mc_from_bits(::Type{T}, words, key) where {T}
    P = T <: Complex ? real(T) : T
    U = Dict(1 => UInt8, 2 => UInt16, 4 => UInt32, 8 => UInt64)[sizeof(P)]
    parts = P[]
    for w in words  # driver-loop: over the case's literal words (data the record carries)
        s = String(w)
        length(s) == 2 * sizeof(P) || throw(McBroken("array $key: a bits word of $(length(s)) digits, its dtype takes $(2 * sizeof(P))"))
        u = parse(UInt64, s; base = 16) % U
        push!(parts, P === Bool ? u != 0 : reinterpret(P, u))
    end
    T <: Complex || return parts
    return T[complex(parts[i], parts[i+1]) for i in 1:2:length(parts)]
end

# version 2 `fill` [mc_fill_bytes] (docs/plans/CONFORMANCE_MEMBER_CASES.md 8.2): n elements of T generated by the rule.
# Every operation is its own statement (rounded on its own: no fused multiply-add), so every language makes the same
# words; then each is stored as a literal element of T.
function mc_fill(::Type{T}, fill, n::Int, key) where {T}
    rule = fill["rule"]
    real_ = T <: AbstractFloat
    start, step, stop = mc_num(fill["start"]), mc_num(fill["step"]), mc_num(fill["stop"])
    lo, hi = mc_num(fill["lo"]), mc_num(fill["hi"])
    vals, times = fill["values"], Int(fill["times"])
    x = Int64(fill["seed"])
    d = 0.0
    if rule == "linspace" && n > 1
        span = stop - start
        d = span / Float64(n - 1)
    end
    out = Vector{T}(undef, n)
    for i in 0:n-1  # driver-loop: over a generated array's elements (the rule's own definition, element by element)
        v, w = 0.0, Int64(0)
        if rule == "arange"
            p = Float64(i) * step
            v = start + p
        elseif rule == "linspace"
            p = Float64(i) * d
            v = (i == n - 1 && n > 1) ? stop : start + p
        elseif rule == "lcg"
            x = (Int64(48271) * x) % Int64(2147483647)   # exact in Int64
            if real_
                u = Float64(x) / 2147483647.0
                span = hi - lo
                p = span * u
                v = lo + p
            else
                ilo, ihi = trunc(Int64, lo), trunc(Int64, hi)
                w = ilo + x % (ihi - ilo + 1)
                v = Float64(w)
            end
        elseif rule == "tile" && !isempty(vals)
            v = mc_num(vals[i % length(vals) + 1])
        elseif rule == "repeat" && !isempty(vals) && times > 0
            v = mc_num(vals[(i ÷ times) % length(vals) + 1])
        else
            throw(McBroken("array $key: its fill could not be read (rule $rule)"))
        end
        if rule != "lcg" || real_
            w = isfinite(v) ? trunc(Int64, v) : Int64(0)
        end
        out[i+1] = mc_store(T, v, w)
    end
    return out
end

# [mc_arrays] one array of the record: literal (its dtype's Julia element type, row-major data, BF16 data are bits: no
# Julia type; version 2: IEEE words `bits` or a `fill` rule), or "$k.field" (the earlier output as the adapter
# answered it, its own dtype and shape; version 2 `reshape`: its elements under another shape)
function mc_array(c::McCase, a)
    ref = a["ref"]
    if ref isa AbstractString && !isempty(ref)
        f = mc_read_ref(c, ref)
        f === nothing && throw(McBroken("array $(a["key"]): $ref cannot be read"))
        shape = Int[e for e in get(a, "shape", Any[])]
        isempty(shape) && return f.raw
        f.raw isa AbstractArray || throw(McBroken("array $(a["key"]): $ref is no array to reshape"))
        flat = mc_flat(f.raw)
        prod(shape) == length(flat) ||
            throw(McBroken("array $(a["key"]): $ref holds $(length(flat)) elements, the reshape asks $(prod(shape))"))
        return mc_shaped(flat, shape)
    end
    dtype, d = a["dtype"], a["data"]
    shape = Int[e for e in a["shape"]]
    dtype == "TEXT" && return String[x for x in d]   # (a vector of texts, shape [n]; no {case_dir} in data, as C)
    if dtype == "BF16"
        # lane final-adapt: the adapter passes a BFloat16 eltype as BF16 (runtime.jl `_is_bf16`); Julia 1.11 and later
        # name one in Core. Its words as the C runner writes them (data, bits and fill as integer words, mc_store's
        # BF16), then reinterpreted once. SKIPPED only on a Julia with no Core.BFloat16 (Base names none before 1.11).
        isdefined(Core, :BFloat16) ||
            throw(McSkip("array $(a["key"]) is BF16: this Julia (before 1.11) has no BFloat16 element type to pass"))
        words = if haskey(a, "bits")
            mc_from_bits(UInt16, a["bits"], a["key"])
        elseif haskey(a, "fill")
            mc_fill(UInt16, a["fill"], prod(shape; init = 1), a["key"])
        else
            UInt16[x for x in d]
        end
        return mc_shaped(collect(reinterpret(getfield(Core, :BFloat16), words)), shape)
    end
    T = get(MC_ARRAY_TYPES, dtype, nothing)
    T === nothing && throw(McBroken("array $(a["key"]): a dtype this runner does not know ($dtype)"))
    data = if haskey(a, "bits")
        mc_from_bits(T, a["bits"], a["key"])
    elseif haskey(a, "fill")
        mc_fill(T, a["fill"], prod(shape; init = 1), a["key"])
    elseif T <: Complex
        T[complex(mc_num(d[i]), mc_num(d[i+1])) for i in 1:2:length(d)]
    elseif T === Bool
        Bool[x != 0 for x in d]
    elseif T <: AbstractFloat
        T[mc_num(x) for x in d]
    else
        T[x for x in d]
    end
    return mc_shaped(data, shape)
end

# ---- the calls

# every plain method's Julia function and its argument form, from the generated table (`_define_estimators`'s rows:
# (function, slot, x, y, w, fit, send_y, base)): (estimator, method) => (function, x: 0 none / 1 X / 2 optional X,
# y taken). A method not in it (the rich form, a hand-written verb) is the package's function of its name (`name!`
# first), called with every input by keyword.
const MC_FUNCTIONS = Dict{Tuple{String,String},Tuple{Any,Int,Bool}}()
for row in Mojolearn._ESTIMATOR_ROWS, d in row[7]  # driver-loop: over the generated methods (once, at load)
    s = getproperty(Mojolearn, d[2])
    MC_FUNCTIONS[(s.estimator, s.name)] = (getproperty(d[8] ? Base : Mojolearn, d[1]), Int(d[3]), d[4] === true)
end
const MC_SLOTS = Dict{Tuple{String,String},Any}((s.estimator, s.name) => s for s in Mojolearn._METHODS)

function mc_function(model, method::String)
    for sym in (Symbol(method * "!"), Symbol(method))
        isdefined(Mojolearn, sym) || continue
        f = getproperty(Mojolearn, sym)
        f isa Function && !isempty(methods(f, Tuple{typeof(model),Vararg{Any}})) && return f
    end
    return nothing
end

# X, y and the named values in the positional slots of their own NAMES in the Julia method that places the most of them
# (wave 17, box job
# cpc1-0092: y given without X, IPWEstimator.fit(y; treatment, p) and StratifiedKFold.split(y), went as the keyword y,
# which the core refuses ("unexpected keyword argument 'y'"), because only the first free slot was tried). A slot
# before the last placed one and not given is its generated default (`nothing` for X / y, `_UNSET` otherwise: the
# wrapper drops it). Answers (the positional values, the keys placed); an input no slot names goes by keyword.
function mc_positions(f, args::Vector{Any}, inputs::Vector{Pair{Symbol,Any}})
    best, placed = Any[], Symbol[]
    isempty(inputs) && return best, placed
    for d in methods(f, Tuple{map(typeof, args)...,Vararg{Any}})  # driver-loop: over the function's methods for the model
        names = Base.method_argnames(d)[2:end]  # (without the function itself)
        d.isva && (names = names[1:end-1])      # (a vararg slot takes no input by name)
        length(names) > length(args) || continue
        rest = names[length(args)+1:end]
        found = Tuple{Int,Symbol,Any}[(i, k, v) for (k, v) in inputs for i in (findfirst(==(k), rest),) if i !== nothing]
        length(found) > length(placed) || continue
        vals = Any[n === :X || n === :y ? nothing : Mojolearn._UNSET for n in rest[1:maximum(first, found)]]
        for (i, _, v) in found
            vals[i] = v
        end
        applicable(f, args..., vals...) || continue
        best, placed = vals, Symbol[k for (_, k, _) in found]
    end
    return best, placed
end

# THE BLOCK ARRAYS BY KEY (one rule for methods, named fits and functions): each key once, in the record's order; a key
# repeated in the record (a list's items: MultiLabelBinarizer's label sets, one entry "y" per sample) or the name of a
# VARIADIC declared array (`variadic`) is the Vector{Any} of its arrays in order, any other key its one array. (Wave 17:
# a repeated key was pushed as repeated keywords and only the last reached the call, lack_b2_mlb / p3prep_multilabel;
# one TEXT sample was split into its labels.)
function mc_block_items(pairs::Vector{Pair{Symbol,Any}}, variadic = ())
    lists = Pair{Symbol,Vector{Any}}[]
    for (k, v) in pairs
        i = findfirst(p -> p.first === k, lists)
        i === nothing ? push!(lists, k => Any[v]) : push!(lists[i].second, v)
    end
    return Pair{Symbol,Any}[k => (length(vs) == 1 && !(String(k) in variadic) ? vs[1] : vs) for (k, vs) in lists]
end
# the names of a method's variadic declared arrays (its rich form's), none for another method
mc_variadic(slot) = slot === nothing || slot.rich === nothing ? String[] : String[a[1] for a in slot.rich.arrays if a[4]]

# [mc_method] a method call through its Julia function: X, y and sample_weight where the function takes them, the
# declared arrays and the values by keyword
function mc_method(c::McCase, on::McState, method::String, call)
    slot = get(MC_SLOTS, (on.cls, method), nothing)
    plain = get(MC_FUNCTIONS, (on.cls, method), nothing)
    # lane fix-julia-r audit: a method whose Julia function is not its core name (MCMC's fit is run!, a protocol is
    # Base's, `:call` the model itself) by the generated table `_GENERIC_OF`; before, mc_function looked for the core
    # name only and the case was SKIPPED
    named = get(Mojolearn._GENERIC_OF, (on.cls, method), nothing)
    f = plain !== nothing ? plain[1] : named === :call ? on.model : named !== nothing ? named :
        mc_function(on.model, method)
    f === nothing && throw(McSkip("$(on.cls).$method: Julia offers no function of that name for the model " *
                                  "(a call by an unknown name cannot be written)"))
    classes = call["classes"]
    kw = mc_values(c, call["values"], slot === nothing ? String[] : slot.position_params)
    # lane del-g2 (core12): a class COUNT goes as the reserved "__classes__" keyword of the named call (was SKIPPED:
    # Julia's fit! sends the class word itself); 0, -1 (labels) and -2 (given) are the words fit! sends by itself
    classes > 0 && push!(kw, :__classes__ => Int64(classes))
    X, y, w = nothing, nothing, nothing
    block = Pair{Symbol,Any}[]
    for a in call["arrays"]
        v = mc_array(c, a)
        to = a["to"]
        if to == "x"
            X = v
        elseif to == "y"
            y = v
        elseif to == "weights"
            w = v
        else
            push!(block, Symbol(a["key"]) => v)
        end
    end
    append!(kw, mc_block_items(block, mc_variadic(slot)))
    if plain === nothing
        # Explicit generated methods can take X or y positionally even when they also
        # accept keywords (kneighbors, for example). Follow the actual Julia method.
        args = f === on.model ? Any[] : Any[on.model]
        # (a value whose name is a positional slot goes there too: HFConfig's getindex(model, key), a protocol with no
        # keywords, was called with the keyword key and Julia's MethodError was the answer)
        inputs = Pair{Symbol,Any}[k => v for (k, v) in ((:X, X), (:y, y)) if v !== nothing]
        append!(inputs, kw)
        vals, placed = mc_positions(f, args, inputs)
        append!(args, vals)
        kw = Pair{Symbol,Any}[p for p in inputs if !(p.first in placed)]
        w === nothing || push!(kw, :sample_weight => w)
        return f(args...; kw...)
    end
    _, xform, takes_y = plain
    args = Any[]
    if xform > 0
        push!(args, X)
    elseif X !== nothing
        push!(kw, :X => X)             # (a method without X given one: the core refuses the keyword in its words)
    end
    if takes_y
        push!(args, y)
    elseif y !== nothing
        push!(kw, :y => y)
    end
    w === nothing || push!(kw, :sample_weight => w)
    return f(on.model, args...; kw...)
end

# version 2 `function` [mc_function]: a public function by path through its generated slot (`_function_call`, what the
# generated function file calls) with every array by its key (an array list's repeated key: its items in order) and
# the values by keyword; its outputs by name (a NamedTuple; one output named by its name)
function mc_public_function(c::McCase, path::String, call)
    f = function_slot(path)
    f === nothing && throw(McSkip("function $path is not offered in Julia (functions_generated.jl's NOT OFFERED list)"))
    values = mc_values(c, call["values"], String[p for p in f.position_params])
    arrays = (; mc_block_items(Pair{Symbol,Any}[Symbol(a["key"]) => mc_array(c, a) for a in call["arrays"]])...)
    got = Mojolearn._function_call(f, arrays, (; values...), ())
    # (wave 17: a function of no output, parallel_classical.fit_arima writing the estimator it is given, answers what
    # `_function_call` answers, read by name; `f.out_names[1]` was a BoundsError, fn265 x4)
    isempty(f.out_names) && return got
    # (wave 2: one output answered beside the RESULT's fields of their own names is already a NamedTuple holding it)
    one = Symbol(f.out_names[1])
    got isa NamedTuple && (length(f.out_names) != 1 || hasproperty(got, one)) && return got
    return NamedTuple{(one,)}((got,))
end

# version 2 `result`: a handle attribute's RESULT (mojolearn_estimator_result) through `_state_attribute`, the reader
# `attribute` calls for a state attribute: its states as models (owned: closed at the case's end), answered as the
# RESULT's fields (the attribute's name: the handles; "family": their families) beside the models
function mc_result(c::McCase, on::McState, name::String)
    # audit r8-core: an attribute the core presents as no state (a multi-output classes_, MultiOutputClassifier's: a
    # RESULT of the items "0", "1") is the RESULT itself, read whole by the runtime's one nested reader, as the C
    # runner reads it (CONFORMANCE_MEMBER_CASES.md section 5: a read of one value answers it at the root); a state or
    # states as before. Was `_state_attribute` for every attribute, which read no field `name` from such a RESULT
    h = Mojolearn._live(on.model)
    form = zeros(Int64, 6)
    # (wave 2, box job cpc1-0080: a VotingClassifier's multi-output classes_ is no presented form: the form ask refuses
    # it, "classes_ is a RESULT: read it with mojolearn_estimator_result", and the case failed before its read. Such an
    # attribute is a RESULT read whole, as the C runner reads every `result` call; only a state form takes the states
    # path.)
    rc = Mojolearn._serially(on.model) do
        ccall(Mojolearn._fp_estimator_attribute_form[], Int64, (Cstring, Int64, Cstring, Ptr{Int64}), on.cls, h, name,
              form)
    end
    rc == 0 || (form[1] = -1; Mojolearn._core_error("attribute_form", rc))  # (the calling thread's refusal read once)
    if form[1] != Mojolearn._PRESENT_STATE && form[1] != Mojolearn._PRESENT_STATES
        return McAnswer(Mojolearn._serially(on.model) do
            r = Ref{Int64}(0)
            Mojolearn._check("estimator_result", ccall(Mojolearn._fp_estimator_result[], Int64,
                                                       (Int64, Cstring, Ptr{Int64}), h, name, r))
            try
                Mojolearn._result_value(r[])
            finally
                ccall(Mojolearn._fp_result_free[], Int64, (Int64,), r[])
            end
        end)
    end
    got = Mojolearn._state_attribute(on.model, h, name)
    models = Any[m for m in (got isa AbstractVector ? got : Any[got])]
    append!(c.owned, models)
    handles = Int64[getfield(m, :handle) for m in models]
    families = Int64[getfield(m, :family) for m in models]
    return McResult(NamedTuple{(Symbol(name), :family)}((handles, families)), models)
end

# version 2 `get_param`: get_params()[key] as the core answers it (mojolearn_estimator_get_param, the text buffer
# protocol of `_get_params`): kind, number, integer, handle (numbers) and text
function mc_get_param(on::McState, key::String)
    m = on.model
    h = Mojolearn._live(m)
    kind, number, integer, handle = Ref{Int64}(-1), Ref{Float64}(0.0), Ref{Int64}(0), Ref{Int64}(0)
    len = Ref{Int64}(-1)
    buf = Vector{UInt8}(undef, Mojolearn._TEXT_FIRST)
    Mojolearn._serially(m) do
        rc = Mojolearn._get_param(h, key, kind, number, integer, buf, len, handle)
        if rc != 0 && len[] >= length(buf)
            resize!(buf, len[] + 1)
            rc = Mojolearn._get_param(h, key, kind, number, integer, buf, len, handle)
        end
        Mojolearn._check("estimator_get_param", rc)
    end
    text = len[] > 0 ? String(buf[1:len[]]) : ""
    return McFields(["kind", "number", "integer", "handle", "text"],
                    Any[Float64(kind[]), number[], Float64(integer[]), Float64(handle[]), text], nothing, on.cls)
end

# ---- the core-forms words (lane adopt-jl-lean; src/capi/tests/member_cases_core_forms.json, the C runner's
# member_cases_run.h ops of the same names)

# a value as data the expectations read: a Tuple or Vector{Any} of numbers as its numbers (get_params' tuple)
mc_plain(v) = (v isa Tuple || v isa Vector{Any}) && !isempty(v) && all(e -> e isa Number, v) ? map(identity, collect(v)) : v

# `get_params`: get_params(model) WHOLE (B4, one mojolearn_estimator_get_params call), one field per key
function mc_get_params(on::McState)
    p = get_params(on.model)
    ks = sort!(collect(keys(p)))
    return McFields(String[String(k) for k in ks], Any[mc_plain(p[k]) for k in ks], nothing, on.cls)
end

# `closed`: the refusal of a call on a CLOSED model of the class (B8b: `_live` asks the closed words AS A REFUSAL and
# reads the core's kind and message), on a clone closed here (the case's own state stays open)
function mc_closed(on::McState)
    k = clone_model(on.model)
    close(k)
    e = try
        Mojolearn._live(k)
        nothing
    catch err
        err
    end
    e isa MojolearnError || throw(McBroken("closed: a closed $(on.cls) was not refused by the core"))
    return McFields(["kind", "message", "text"], Any[String(e.kind), e.text, e.text], nothing, on.cls)
end

# `items_refuse`: mojolearn_estimator_attribute_items with *items MOJOLEARN_ITEMS_REFUSE (R13: the core refuses a
# non-list attribute in its words; Julia reads no attribute by items, so the entry is reached by its symbol here)
function mc_items_refuse(on::McState, name::String)
    h = Mojolearn._live(on.model)
    fp = Mojolearn.Libdl.dlsym(Mojolearn._LIB[], :mojolearn_estimator_attribute_items)
    items = Ref{Int64}(-2)
    Mojolearn._serially(on.model) do
        Mojolearn._check("estimator_attribute_items",
                         ccall(fp, Int64, (Cstring, Int64, Cstring, Ptr{Int64}), on.cls, h, name, items))
    end
    return McFields(["items"], Any[items[]], nothing, on.cls)
end

# `state_save`: save_state(model)'s blob and the class the BLOB holds (R15: mojolearn_state_class, no framing read)
function mc_state_save(on::McState)
    blob = save_state(on.model).blob
    fp = Mojolearn.Libdl.dlsym(Mojolearn._LIB[], :mojolearn_state_class)
    cls = Mojolearn._text_answer("state_class") do buf, cap, len
        GC.@preserve blob ccall(fp, Int64, (Ptr{UInt8}, Int64, Ptr{UInt8}, Int64, Ptr{Int64}), blob, length(blob), buf,
                                cap, len)
    end
    return McFields(["class", "length"], Any[cls, Float64(length(blob))], blob, cls)
end

# `named_fit`: the fit through the package's one member call asking its RESULT (B2: the result object's fields and
# "@result_class", which the public fit! leaves out of its NamedTuple), as `_fit!` asks it
function mc_named_fit(c::McCase, on::McState, method::String, call)
    slot = get(MC_SLOTS, (on.cls, method), nothing)
    slot === nothing && throw(McSkip("$(on.cls).$method: no slot of that method in Julia"))
    Mojolearn._usable(slot)
    kw = mc_values(c, call["values"], slot.position_params)
    X, y, w = nothing, nothing, nothing
    block = Pair{Symbol,Any}[]
    for a in call["arrays"]
        v = mc_array(c, a)
        to = a["to"]
        to == "x" ? (X = v) : to == "y" ? (y = v) : to == "weights" ? (w = v) : push!(block, Symbol(a["key"]) => v)
    end
    append!(kw, mc_block_items(block, mc_variadic(slot)))
    m = on.model
    h = Mojolearn._live(m)
    xa = X === nothing ? Mojolearn._NO_ARR : Mojolearn._x_arg(X, slot)
    ya = Mojolearn._y_arg(y)
    wa = w === nothing ? Mojolearn._NO_ARR : Mojolearn._weights_arg(w)
    named = Mojolearn._keywords((; kw...))
    # (lane fields-form: the RESULT's one read, its "@result_class" form field from the same read)
    reader = r -> begin
        rd = Mojolearn._result_read(r)
        merge(Mojolearn._result_tree(rd),
              NamedTuple{(Symbol("@result_class"),)}((Mojolearn._one_text(Mojolearn._read_field(rd, "@result_class")),)))
    end
    got = Mojolearn._serially(m) do
        Mojolearn._call!(m, h, slot.op, slot.fit_output, xa, ya, wa, named, nothing, 0, 0, nothing, true; fit = true,
                         reader = reader)
    end
    Mojolearn._after_fit!(m)
    return got
end

# a model of the class the core answers for state `h` (version 2 `states`, `ctor`): owned by the model from here on
function mc_adopt(h::Int64, family::Int64)
    cls = Mojolearn._state_class_name(h)
    return McState(Mojolearn._model(Estimator{cls}, h, family, Pair{Symbol,Any}[]), String(cls))
end

# [mc_make] a state of `cls` by the package's constructor; construct values as the E records' (positions from 1).
# Version 2 `ctor`: a named constructor ("SCVI.load") makes a state of the class the core answers (the entry's name
# goes to the construction, `_construct`'s `entry`; the model is re-made of the core's class around the same state).
function mc_make(c::McCase, cls::AbstractString, construct)
    if occursin('.', cls)
        owner = Symbol(split(cls, '.')[1])
        hasmethod(Estimator{owner}, Tuple{}) ||
            throw(McSkip("named constructor $cls: its class $owner is not offered in Julia"))
        T = Estimator{owner}
        params = mc_construct(c, construct, String[String(p) for p in Mojolearn._position_params(T)])
        # the generated function of the named constructor (`from_checkpoint(Estimator{:X}; ...)`: its entry's types)
        # where Julia has one, else the construction by the entry's name
        ctor = Symbol(split(cls, '.')[2])
        f = isdefined(Mojolearn, ctor) ? getproperty(Mojolearn, ctor) : nothing
        m = f isa Function && hasmethod(f, Tuple{Type{T}}) ? f(T; params...) :
            Mojolearn._construct(T, (; params...), (); entry = String(cls))
        core = String(Mojolearn._state_class_name(getfield(m, :handle)))
        core == String(owner) && return McState(m, core)
        h, family = getfield(m, :handle), getfield(m, :family)
        setfield!(m, :handle, Int64(0))     # (the state passes to the model of the core's class: freed once, by it)
        return mc_adopt(h, family)
    end
    _served(cls) || throw(McSkip("estimator $cls is not offered in Julia (no constructor in estimators_generated.jl)"))
    T = Estimator{Symbol(cls)}
    params = mc_construct(c, construct, String[String(p) for p in Mojolearn._position_params(T)])
    m = T(; params...)
    # lane fix-convc-audit (the C runner's rule, src/capi/tests/member_cases_run.h `mc_make`): the state is of the class
    # the core answers, always (a named constructor's state is the class it constructs: LanguageModel(config) is a
    # Sequential, whose methods a later call names); the case's name when they agree
    core = String(Mojolearn._state_class_name(getfield(m, :handle)))
    core == String(cls) && return McState(m, core)
    h, family = getfield(m, :handle), getfield(m, :family)
    setfield!(m, :handle, Int64(0))     # (the state passes to the model of the core's class: freed once, by it)
    return mc_adopt(h, family)
end

# version 2 `framework` [mc_make]: the package's `from_framework` (mojolearn_estimator_new_framework: the framework's
# model and mode, the construct values as keywords), its class the core's answer (lane thin9-g2: was SKIPPED, no entry)
function mc_make_framework(c::McCase, fw, construct)
    m = Mojolearn.from_framework(String(fw["framework"]), String(fw["model"]), String(fw["mode"]); mc_construct(c, construct)...)
    return McState(m, String(Mojolearn._state_class_name(getfield(m, :handle))))
end

# f() and its error: (answer, nothing) or (nothing, err); a McSkip or a McBroken passes through
function mc_try(f)
    try
        return f(), nothing
    catch err
        (err isa McSkip || err isa McBroken) && rethrow()
        # (wave 10: an error of the adapter itself, not the core's refusal (MethodError: no method matching
        # String(::UInt8), BoundsError), is logged with its backtrace, so its failure names the runtime line; the case's
        # outcome is unchanged)
        err isa MojolearnError || @error "an adapter error, not the core's refusal" exception = (err, catch_backtrace())
        return nothing, err
    end
end

# the words of an error: the core's refusal text, or the adapter's error as shown
mc_words(err) = err isa MojolearnError ? err.text : sprint(showerror, err)

# [mc_refusal_here] the refusal of this call that applies on this library's column (nothing: none)
function mc_refusal_here(list)
    for r in list
        mc_column(r["column"]) === true && return r
    end
    return nothing
end

# [mc_or_served] version 2: the refusal lets the call be served (then its expectations are checked)
mc_or_served(r) = r !== nothing && get(r, "or_served", false) === true

# [mc_check_refusal] the error against refusal `r` (match text / prefix / contains / not_contains / any; version 2
# `contains_all`: every phrase of "also" in the words too). Only the core's refusal (a MojolearnError) counts: any
# other error is the runner's or the adapter's, and fails.
function mc_check_refusal(c::McCase, err, r)
    match, want = r["match"], String(r["text"])
    err === nothing && return mc_fail(c, "was not refused (expected $match \"$want\")")
    err isa MojolearnError || return mc_fail(c, "not the core's refusal: $(mc_words(err)) (expected $match \"$want\")")
    got = err.text
    # (the runtime keeps a refusal's "\n@<name>: <value>" field lines apart: the message is compared)
    want_message = (at = findfirst("\n@", want); at === nothing ? want : want[1:prevind(want, first(at))])
    good = match == "text" ? (got == want || (!isempty(err.fields) && got == want_message)) :
           match == "prefix" ? startswith(got, want) :
           match == "contains" ? occursin(want, got) :
           match == "not_contains" ? (!isempty(got) && !occursin(want, got)) :
           match == "any" ? !isempty(got) : false
    for p in get(r, "also", Any[])
        good && (good = occursin(String(p), got))
    end
    good || mc_fail(c, "refused with\n  got:  $got\n  want ($match): $want")
    return nothing
end

# ---- the expectations [mc_close, mc_view_of, mc_other_side, mc_expect]

function mc_close(got::Float64, want::Float64, tol::Float64, rtol::Float64, absolute::Bool)
    if absolute
        got, want = abs(got), abs(want)
    end
    isnan(want) && return isnan(got)
    tol == 0.0 && rtol == 0.0 && return reinterpret(UInt64, got) == reinterpret(UInt64, want)  # the same bits
    isinf(want) && return got == want
    return abs(got - want) <= tol + rtol * abs(want)
end

mc_joined(f::McField) = f.texts === nothing ? nothing : join(f.texts, '\n') * '\n'

# version 2 [mc_view]: a side of an expectation: its elements, rows x cols, and each one's flat index in the output
mutable struct McView
    v::Vector{Float64}
    rows::Int
    cols::Int
    idx::Vector{Int}
end

# [mc_view_of] the view of field f under the expectation's `<prefix>at / row / col / apply` (prefix "" or "ref_"):
# rows x cols are a rank-2 output's extents, else rows the first axis and cols the rest (rank 0 / 1: cols 1). nothing
# (recorded) when an index is outside the output.
function mc_view_of(c::McCase, f::McField, x, prefix::String, what::String)
    n = length(f.values)
    rows = !isempty(f.shape) && f.shape[1] > 0 ? f.shape[1] : n
    cols = rows > 0 ? max(n ÷ rows, 1) : 1
    w = McView(copy(f.values), rows, cols, collect(0:n-1))
    at, row, col = get(x, prefix * "at", nothing), get(x, prefix * "row", nothing), get(x, prefix * "col", nothing)
    if at !== nothing || row !== nothing || col !== nothing
        rr = row === nothing ? 0 : Int(row)
        cc = col === nothing ? 0 : Int(col)
        rr < 0 && (rr += w.rows)
        cc < 0 && (cc += w.cols)
        if (row !== nothing && !(0 <= rr < w.rows)) || (col !== nothing && !(0 <= cc < w.cols))
            return mc_fail(c, "$what: $(prefix)row / $(prefix)col outside its $(w.rows) x $(w.cols)")
        end
        m = at !== nothing ? length(at) : (row !== nothing && col !== nothing ? 1 : (row !== nothing ? w.cols : w.rows))
        idx = Int[]
        for i in 0:m-1
            flat = if at !== nothing
                k = Int(at[i+1])
                k < 0 ? k + n : k
            elseif row !== nothing && col !== nothing
                rr * w.cols + cc
            elseif row !== nothing
                rr * w.cols + i
            else
                i * w.cols + cc
            end
            0 <= flat < n || return mc_fail(c, "$what: element $flat is outside its $n")
            push!(idx, flat)
        end
        w = McView(f.values[idx .+ 1], m, 1, idx)
    end
    apply = get(x, prefix * "apply", nothing)
    (apply === nothing || isempty(apply)) && return w
    if apply in ("exp", "log", "sqrt", "neg", "abs")
        # (log / sqrt of a negative element: NaN, as C's libm answers; Julia's would throw a DomainError)
        op = apply == "exp" ? exp : apply == "log" ? (e -> e < 0 ? NaN : log(e)) :
             apply == "sqrt" ? (e -> e < 0 ? NaN : sqrt(e)) : apply == "neg" ? (-) : abs
        w.v = Float64[op(e) for e in w.v]
        return w
    end
    if apply == "sort_rows"
        for i in 0:w.rows-1
            r = i*w.cols+1:(i+1)*w.cols
            w.v[r] = sort(w.v[r])
        end
        return w
    end
    if apply == "transpose"
        t = similar(w.v)
        for i in 0:w.rows-1, j in 0:w.cols-1
            t[j*w.rows+i+1] = w.v[i*w.cols+j+1]
        end
        w.v, w.rows, w.cols = t, w.cols, w.rows
        return w
    end
    # the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows)
    per_row = apply in ("sum_rows", "argmax_rows")
    m, span = per_row ? (w.rows, w.cols) : (1, length(w.v))
    out = Float64[]
    for i in 0:m-1
        p = w.v[i*span+1:i*span+span]
        acc, best = 0.0, 1
        for j in 1:span
            if apply == "argmax_rows"
                p[j] > p[best] && (best = j)
            elseif apply == "count_nonzero"
                acc += p[j] != 0.0 ? 1.0 : 0.0
            else
                acc += p[j]
            end
        end
        push!(out, apply == "argmax_rows" ? Float64(best - 1) : apply == "count" ? Float64(span) :
                   apply == "mean" ? (span > 0 ? acc / Float64(span) : NaN) : acc)
    end
    return McView(out, m, 1, collect(0:m-1))
end

# [mc_other_side] the other side of a relation: the reference read, its ref_* view, then ref_scale / ref_shift and
# ref_plus / ref_minus element by element (a one-element side broadcast); nothing (recorded) on a problem
function mc_other_side(c::McCase, x, ref::AbstractString, what::String)
    g = mc_read_ref(c, ref)
    g === nothing && return nothing
    w = mc_view_of(c, g, x, "ref_", what)
    w === nothing && return nothing
    haskey(x, "ref_scale") && (w.v = Float64[mc_num(x["ref_scale"]) * e for e in w.v])
    haskey(x, "ref_shift") && (w.v = Float64[e + mc_num(x["ref_shift"]) for e in w.v])
    for (key, minus) in (("ref_plus", false), ("ref_minus", true))
        haskey(x, key) || continue
        h = mc_read_ref(c, x[key])
        h === nothing && return nothing
        (length(h.values) == length(w.v) || length(h.values) == 1) ||
            return mc_fail(c, "$what: $(x[key]) holds $(length(h.values)) elements, the other side $(length(w.v))")
        for i in eachindex(w.v)
            d = h.values[length(h.values) == 1 ? 1 : i]
            w.v[i] = minus ? w.v[i] - d : w.v[i] + d
        end
    end
    return w
end

# [mc_expect] one expectation `x` of the call's output (slot s)
function mc_expect(c::McCase, s, x)
    here = mc_column(x["column"])
    here === nothing && return mc_fail(c, "an expectation's column word this runner does not know: $(x["column"])")
    here || return nothing
    of = String(x["of"])
    what = isempty(of) ? "its output" : of
    if get(x, "absent", false) === true
        # version 2 `absent`: the call answers no output of that name
        mc_read(c, s, of; quiet = true) === nothing || mc_fail(c, "$what: answered, expected absent")
        return nothing
    end
    tol, rtol, absolute = mc_num(x["tolerance"]), mc_num(x["rtol"]), x["abs"] === true
    shift = get(x, "positions", false) === true
    want_of(v) = (w = mc_num(v); shift ? mc_base1(w) : w)
    f = mc_read(c, s, of)
    f === nothing && return nothing
    if haskey(x, "dtype") && f.dtype != x["dtype"]
        mc_fail(c, "$what: dtype $(f.dtype), expected $(x["dtype"])")
    end
    if haskey(x, "shape")
        want = Int[e for e in x["shape"]]
        # (version 2 `shape_any`: an expected extent -1 matches any)
        length(f.shape) == length(want) && all(want[k] < 0 || f.shape[k] == want[k] for k in eachindex(want)) ||
            mc_fail(c, "$what: shape $(f.shape) differs from the expected shape $want")
    end
    if f.texts !== nothing && (haskey(x, "at") || haskey(x, "count"))
        # lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values
        # are its texts, never a numeric view, which a TEXT field does not have: `count` counts them, `at` selects them
        # for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
        haskey(x, "count") && length(f.texts) != x["count"] &&
            mc_fail(c, "$what: $(length(f.texts)) elements, expected $(x["count"])")
        if haskey(x, "at")
            for k in x["at"]
                if !(0 <= k < length(f.texts))
                    mc_fail(c, "$what: value $k is outside its text")
                elseif haskey(x, "text") && f.texts[k + 1] != mc_text(x["text"])
                    mc_fail(c, "$what[$k]: text\n  got:  $(f.texts[k + 1])\n  want: $(mc_text(x["text"]))")
                end
            end
            return nothing
        end
    end
    if haskey(x, "text")
        want = mc_text(x["text"])  # (version 2 `case_dir_expect`)
        (f.texts === nothing || isempty(f.texts) || f.texts[1] != want) &&
            mc_fail(c, "$what: text\n  got:  $(f.texts === nothing || isempty(f.texts) ? "(no text)" : f.texts[1])\n  want: $want")
    end
    for (key, neg) in (("contains", false), ("not_contains", true))
        haskey(x, key) || continue
        t = mc_joined(f)
        for p in x[key]
            phrase = mc_text(p)
            has = t !== nothing && occursin(phrase, t)
            has == neg && mc_fail(c, "$what: the text $(neg ? "holds" : "lacks") \"$phrase\": " *
                                     "$(t === nothing ? "(no text)" : first(t, 600))")
        end
    end
    w = mc_view_of(c, f, x, "", what)
    w === nothing && return nothing
    v, n = w.v, length(w.v)
    if haskey(x, "values")
        want = Float64[want_of(e) for e in x["values"]]
        n == length(want) || mc_fail(c, "$what: $n elements, expected $(length(want))")
        for i in 1:min(n, length(want))
            mc_close(v[i], want[i], tol, rtol, absolute) ||
                mc_fail(c, "$what[$(i - 1)] = $(v[i]), expected $(want[i]) (tolerance $tol, rtol $rtol" *
                           "$(absolute ? ", sign-free" : ""))")
        end
    end
    if haskey(x, "bits")
        # version 2 `bits`: the selected elements' stored words (a complex output: its parts)
        words = x["bits"]
        n == length(words) || mc_fail(c, "$what: $n elements, expected $(length(words)) words")
        for i in 1:min(n, length(words))
            word = String(words[i])
            k = w.idx[i] + 1
            good = f.size > 0 && length(word) == 2 * f.size && k <= length(f.words) &&
                   parse(UInt64, word; base = 16) == f.words[k]
            good || mc_fail(c, "$what[$(i - 1)]: stored word differs from $word")
        end
    end
    for (key, differ) in (("same_as", false), ("differs_from", true))
        haskey(x, key) || continue
        ref = String(x[key])
        if f.texts !== nothing && !haskey(x, "ref_apply") && !haskey(x, "at")
            # a TEXT output against another: value for value
            g = mc_read_ref(c, ref)
            g === nothing && continue
            same = g.texts !== nothing && g.texts == f.texts
            same == differ && mc_fail(c, "$what $(differ ? "is the same as" : "differs from") $ref")
            continue
        end
        o = mc_other_side(c, x, ref, what)
        o === nothing && continue
        same = length(o.v) == n || length(o.v) == 1 || n == 1
        for i in 1:max(n, length(o.v))
            same || break
            same = mc_close(v[n == 1 ? 1 : i], o.v[length(o.v) == 1 ? 1 : i], differ ? 0.0 : tol, differ ? 0.0 : rtol,
                            absolute)
        end
        same == differ && mc_fail(c, "$what $(differ ? "is the same as" : "differs from") $ref")
    end
    for (which, key) in enumerate(("less_than", "at_most", "ratio_to"))
        # version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
        haskey(x, key) || continue
        ref = String(x[key])
        o = mc_other_side(c, x, ref, what)
        o === nothing && continue
        if length(o.v) != n && length(o.v) != 1 && n != 1
            mc_fail(c, "$what: $n elements against $ref's $(length(o.v))")
            continue
        end
        ratio = haskey(x, "ratio") ? mc_num(x["ratio"]) : 0.0
        for i in 1:max(n, length(o.v))
            a, b = v[n == 1 ? 1 : i], o.v[length(o.v) == 1 ? 1 : i]
            good = which == 1 ? a < b : which == 2 ? a <= b + tol : abs(a / b - ratio) <= tol + rtol * abs(ratio)
            if !good
                mc_fail(c, "$what[$(i - 1)] = $a is not $key $ref ($b$(which == 3 ? ", ratio" : ""))")
                break
            end
        end
    end
    if haskey(x, "finite")
        i = findfirst(e -> !isfinite(e), v)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(v[i]) is not finite")
    end
    if get(x, "nan", false) === true
        i = findfirst(e -> !isnan(e), v)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(v[i]) is not NaN")
    end
    f.texts === nothing && haskey(x, "count") && n != x["count"] && mc_fail(c, "$what: $n elements, expected $(x["count"])")
    if get(x, "distinct", false) === true
        pairs_ = [(i, j) for i in 1:n for j in i+1:n]
        k = findfirst(ij -> v[ij[1]] == v[ij[2]], pairs_)
        if k !== nothing
            i, j = pairs_[k]
            mc_fail(c, "$what[$(i - 1)] = $what[$(j - 1)] = $(v[i]): not distinct")
        end
    end
    if haskey(x, "partition")
        # the same grouping as the labels: equal here iff equal there (labels up to renaming)
        labels = Float64[want_of(e) for e in x["partition"]]
        if n != length(labels)
            mc_fail(c, "$what: $n elements, the partition $(length(labels))")
        else
            pairs_ = [(a, b) for a in 1:n for b in a+1:n]
            k = findfirst(ab -> (v[ab[1]] == v[ab[2]]) != (labels[ab[1]] == labels[ab[2]]), pairs_)
            if k !== nothing
                a, b = pairs_[k]
                mc_fail(c, "$what: elements $(a - 1) and $(b - 1) are $(v[a] == v[b] ? "together" : "apart"), " *
                           "the partition has them $(labels[a] == labels[b] ? "together" : "apart")")
            end
        end
    end
    if haskey(x, "range")
        lo, hi = mc_num(x["range"][1]), mc_num(x["range"][2])
        i = findfirst(e -> !(e >= lo && e <= hi), v)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(v[i]) is outside [$lo, $hi]")
    end
    if haskey(x, "rows_sum")
        want = mc_num(x["rows_sum"])
        rows = length(f.shape) == 2 && n == length(f.values) ? f.shape[1] : 1
        cols = rows > 0 && n > 0 ? n ÷ rows : 0
        for i in 0:rows-1
            sum_i = 0.0
            for j in 1:cols
                sum_i += v[i * cols + j]
            end
            abs(sum_i - want) <= tol + rtol * abs(want) ||
                mc_fail(c, "$what row $i sums to $sum_i, expected $want (tolerance $tol, rtol $rtol)")
        end
    end
    if haskey(x, "monotone")
        up = x["monotone"] == "up"
        i = findfirst(k -> up ? v[k] < v[k-1] : v[k] > v[k-1], 2:n)
        i === nothing || mc_fail(c, "$what is not monotone $(x["monotone"]) at $i")
    end
    for (key, negate) in (("in_set", false), ("not_in", true))
        # in_set: every element is one of these; not_in (version 2): none is
        haskey(x, key) || continue
        set = Float64[want_of(e) for e in x[key]]
        i = findfirst(e -> any(t -> mc_close(e, t, tol, rtol, absolute), set) == negate, v)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(v[i]) is $(negate ? "one of" : "in none of") the expected values")
    end
    return nothing
end

# ---- one call of the case [mc_call, mc_take_states]

# [mc_take_states] version 2 `states`: each {of, at, as} of the call's answer taken as a state of the case: a RESULT's
# model (its handle and family); a model (or a list of them) the adapter answered; else the output's int64 words: with
# a "family" output handle = of[at], family = family[at]; else the pairs family = of[2 at], handle = of[2 at + 1]
function mc_take_states(c::McCase, answer, list)
    for t in list
        of, at, as = String(t["of"]), Int(t["at"]), String(t["as"])
        if answer isa McResult
            k = something(findfirst(==(Symbol(of)), keys(answer.value)), 0)
            if k == 1 && at < length(answer.models)
                m = answer.models[at+1]
                filter!(e -> e !== m, c.owned)
                c.slots[as] = McState(m, String(Mojolearn._estimator_name(m)))
                continue
            end
        end
        f = mc_read(c, answer, of)
        f === nothing && continue
        raw = f.raw
        if raw isa Estimator && at == 0
            c.slots[as] = McState(raw, String(Mojolearn._estimator_name(raw)))
            continue
        elseif raw isa AbstractVector && at < length(raw) && raw[at+1] isa Estimator
            c.slots[as] = McState(raw[at+1], String(Mojolearn._estimator_name(raw[at+1])))
            continue
        end
        fam = mc_read(c, answer, "family"; quiet = true)
        words = f.size == 8 ? Int64[reinterpret(Int64, u) for u in f.words] : Int64[Int64(e) for e in f.values]
        family, state = Int64(-1), Int64(0)
        if fam !== nothing && at < length(words) && at < length(fam.values)
            state, family = words[at+1], Int64(fam.values[at+1])
        elseif fam === nothing && 2 * at + 1 < length(words)
            family, state = words[2*at+1], words[2*at+2]
        end
        state == 0 && (mc_fail(c, "states: $of holds no state at $at"); continue)
        c.slots[as] = mc_adopt(state, family)
    end
    return nothing
end

function mc_call(c::McCase, call)
    op, name, on_name, as = String(call["op"]), String(call["name"]), String(call["on"]), String(call["as"])
    c.op = op
    on = nothing
    if !(op in ("make", "load", "function", "state_load"))
        on = get(c.slots, on_name, nothing)
        on isa McState || return mc_fail(c, "on $on_name: no such state (refused, or never made)")
    end
    answer, err = nothing, nothing
    if op == "method" && get(call, "named_fit", false) === true
        answer, err = mc_try(() -> McAnswer(mc_named_fit(c, on, name, call)))
    elseif op == "method"
        answer, err = mc_try(() -> McAnswer(mc_method(c, on, name, call)))
    elseif op == "present" || op == "attribute_cm"
        # lane adopt-jl-lean (B1, B6): `attribute` is one mojolearn_estimator_present call, read column-major at every
        # rank; a composed answer's fields by name (a NamedTuple), any other value as the field `name`
        answer, err = mc_try() do
            v = attribute(on.model, name)
            v isa NamedTuple ? McAnswer(v) : McFields([name], Any[v], nothing, "")
        end
    elseif op == "get_params"
        name == "deep" && throw(McSkip("get_params(model) is Python's get_params(deep=False); Julia offers no deep form"))
        answer, err = mc_try(() -> mc_get_params(on))
    elseif op == "closed"
        answer, err = mc_try(() -> mc_closed(on))
    elseif op == "items_refuse"
        answer, err = mc_try(() -> mc_items_refuse(on, name))
    elseif op == "state_save"
        answer, err = mc_try(() -> mc_state_save(on))
    elseif op == "state_load"
        blob = get(c.slots, on_name, nothing)
        (blob isa McFields && blob.bytes !== nothing) ||
            return mc_fail(c, "state_load $on_name: no state blob (the state_save refused, or never made)")
        _served(blob.cls) || throw(McSkip("estimator $(blob.cls) is not offered in Julia (restore_state makes its type)"))
        answer, err = mc_try(() -> McState(restore_state(SavedState(blob.cls, Pair{Symbol,Any}[], true, blob.bytes)),
                                           blob.cls))
    elseif op == "attribute"
        answer, err = mc_try(() -> McFields([name], Any[attribute(on.model, name)], nothing, ""))
    elseif op == "digest"
        answer, err = mc_try(() -> McFields(["digest"], Any[fitted_digest(on.model)], nothing, ""))
    elseif op == "training_digest"
        answer, err = mc_try(() -> McFields(["digest"], Any[training_digest(on.model)], nothing, ""))
    elseif op == "get_param"
        answer, err = mc_try(() -> mc_get_param(on, name))
    elseif op == "function"
        answer, err = mc_try(() -> McAnswer(mc_public_function(c, name, call)))
    elseif op == "result"
        answer, err = mc_try(() -> mc_result(c, on, name))
    elseif op == "save"
        answer, err = mc_try() do
            bytes = save_model(on.model)
            McFields(["format", "length"], Any[model_format(bytes), Float64(length(bytes))], bytes, on.cls)
        end
    elseif op == "load"
        blob = get(c.slots, on_name, nothing)
        (blob isa McFields && blob.bytes !== nothing) ||
            return mc_fail(c, "load $on_name: no saved bytes (the save refused, or never made)")
        _served(blob.cls) || throw(McSkip("estimator $(blob.cls) is not offered in Julia (load_model takes its type)"))
        answer, err = mc_try(() -> McState(load_model(Estimator{Symbol(blob.cls)}, blob.bytes), blob.cls))
    elseif op == "make"
        fw = get(call, "framework", nothing)
        answer, err = mc_try(() -> fw === nothing ? mc_make(c, name, call["construct"]) :
                                   mc_make_framework(c, fw, call["construct"]))
    elseif op == "clone"
        answer, err = mc_try(() -> McState(clone_model(on.model), on.cls))
    elseif op == "set_params"
        answer, err = mc_try(() -> (set_params!(on.model; mc_values(c, call["values"])...); nothing))
    else
        return mc_fail(c, "an op this runner does not know: $op")
    end
    # a state made by this call is the case's (closed at its end, refused calls after it or not)
    answer isa McState && (c.slots[isempty(as) ? "#$(c.call)" : as] = answer)
    refusal = mc_refusal_here(call["refusal"])
    err === nothing && mc_or_served(refusal) && (refusal = nothing)   # version 2: served, so checked
    if refusal !== nothing
        mc_check_refusal(c, err, refusal)
    elseif err !== nothing
        mc_fail(c, "$(isempty(name) ? op : name) refused: $(mc_words(err))")
    else
        for x in call["expect"]
            mc_expect(c, answer, x)
        end
        haskey(call, "states") && mc_take_states(c, answer, call["states"])   # version 2
    end
    # any other answer is kept under `as` (an input or a reference of later calls)
    if !(answer isa McState) && answer !== nothing && !isempty(as) && err === nothing && refusal === nothing
        c.slots[as] = answer
    end
    return nothing
end

# ---- one case [mc_files, mc_run_case]

function mc_files(c::McCase, files)
    for f in files
        path = joinpath(mc_case_dir(), String(f["name"]))
        try
            mkpath(dirname(path))
            hex = get(f, "hex", nothing)
            # (version 2 `hex`: the file's bytes)
            hex isa AbstractString ? write(path, hex2bytes(String(hex))) : write(path, String(f["text"]))
        catch err
            mc_fail(c, "the case's file $path could not be written: $(sprint(showerror, err))")
            return false
        end
    end
    return true
end

# every state of the case closed once [mc_case_free]
function mc_case_free(c::McCase)
    for s in values(c.slots)
        s isa McState && s.model isa Estimator && close(s.model)
    end
    for m in c.owned
        m isa Estimator && close(m)
    end
    empty!(c.slots)
    empty!(c.owned)
    return nothing
end

# one M record: (case, :replayed | :column (another column's) | the reason it is SKIPPED)
function mc_run_case(r)
    c = McCase(String(r["lane"]), String(r["name"]), -1, "make", Dict{String,Any}(), String[], Any[])
    here = mc_column(r["column"])
    if here === nothing
        mc_fail(c, "a column word this runner does not know: $(r["column"])")
        return c, :replayed
    end
    here || return c, :column
    # version 2 [mc_word_known]: every word the case uses is one this runner implements (a partly updated runner never
    # passes a case by ignoring a key); a word Julia cannot run SKIPS the case with the reason
    for w in get(r, "words", Any[])
        word = String(w)
        haskey(MC_WORDS_CANNOT, word) && return c, "word $word: $(MC_WORDS_CANNOT[word])"
        if !(word in MC_WORDS)
            mc_fail(c, "a word this runner does not implement: $word")
            return c, :replayed
        end
    end
    try
        mc_files(c, r["files"]) || return c, :replayed
        est = r["estimator"]
        if est !== nothing
            made, err = mc_try(() -> mc_make(c, est, r["construct"]))
            made === nothing || (c.slots["\$self"] = made)
            refusal = mc_refusal_here(r["refusal"])
            err === nothing && mc_or_served(refusal) && (refusal = nothing)   # version 2
            if refusal !== nothing
                mc_check_refusal(c, err, refusal)
                return c, :replayed
            end
            if err !== nothing
                mc_fail(c, "$est refused: $(mc_words(err))")
                return c, :replayed
            end
        end
        for (k, call) in enumerate(r["calls"])
            c.call = k - 1
            try
                mc_call(c, call)
            catch err
                err isa McSkip && rethrow()
                # (a record this runner cannot read: a FAIL naming the call, never read as a refusal)
                mc_fail(c, "the runner could not make the call: $(sprint(showerror, err))")
            end
        end
        return c, :replayed
    catch err
        err isa McSkip || rethrow()
        return c, err.why
    finally
        mc_case_free(c)
    end
end
