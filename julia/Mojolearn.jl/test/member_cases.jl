# SPDX-License-Identifier: Apache-2.0
#
# THE MEMBER CASE INTERPRETER of the Julia runner (lane mrun-g2, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md;
# the records: tools/ops/conformance_cases.py `member_records`; the reference: src/capi/tests/member_cases_run.h, whose
# function each function below names in brackets). Included by runtests.jl after its helpers (_RECORDS, COLUMN,
# named_values, case_value, rowmajor, _served, _NUMBER_WORDS).
#
# Each M record of the case file is ONE CASE: make the case's estimator by name through the package's own constructor
# (`Estimator{:Name}(; construct...)`), then each call in order through the PUBLIC API: the method's Julia function
# (`fit!`, `predict`, `forward`, ...), `attribute`, `save_model` / `model_format` / `load_model`, `clone_model`,
# `set_params!`, `fitted_digest`. A call's inputs are literal (the record's values and arrays, row-major) or named
# earlier results ("$k": a state; "$k.field": an output, passed as the adapter answered it). After the call, the
# refusal that applies on this library's column (exact text, prefix, substring, a text lacking a substring, or any) or
# else every expectation that applies, with the C runner's meanings (values within tolerance + rtol * |want|, 0 the
# same float64 bits; abs; text; contains / not_contains; dtype; shape; same_as / differs_from; finite; range;
# rows_sum; monotone; in_set). There is NO per-case code.
#
# What Julia cannot run is SKIPPED with the case's name and the reason (never passed): an estimator or a method the
# package does not offer (no constructor / no function of that name: a call by an unknown name cannot be written), an
# array of dtype BF16 (no BFloat16 element type in Base), a fit's `classes` word other than "none" / "labels" (Julia's
# fit! takes the caller's labels and sends the class word itself).
#
# Positions: a Julia state counts from 1 (mojolearn_estimator_index_base 1). A value of a keyword the method or the
# constructor marks a position is sent from 1 (+1 to each value >= 0; -1, the core's none, as it is), as the function
# cases do; an expectation the record marks `"positions": true` is compared from 1 the same way (the generator owes
# that mark: lane mrun-g2 RESULT, FOR tools/ops/conformance_cases.py).
#
# OWNERSHIP: every state a case makes (its make, a load, a clone, a make call) is closed at the case's end
# (`close`, idempotent; the collector would free it later otherwise), as mc_case_free frees them; every input array
# is a Julia array the case's slots and locals keep alive to its end.
#
# Serial by nature: one case at a time in one process (the cases share one library load and its process state; a case
# is a handful of small calls), as the C runner.

using Mojolearn: fitted_digest, save_model, load_model, model_format, clone_model, set_params!, attribute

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
struct McFields           # an attribute ("<name>"), a digest ("digest"), a save ("format", "length"; its bytes)
    names::Vector{String}
    values::Vector{Any}
    bytes::Union{Nothing,Vector{UInt8}}
    cls::String
end

mutable struct McCase
    lane::String
    name::String
    call::Int                 # the call being run (-1: the case's make)
    op::String
    slots::Dict{String,Any}
    fails::Vector{String}
end

# [mc_fail]
function mc_fail(c::McCase, msg::AbstractString)
    head = c.call < 0 ? "member case $(c.lane).$(c.name) (the make)" :
                        "member case $(c.lane).$(c.name) call $(c.call) ($(c.op))"
    push!(c.fails, "$head: $msg")
    return nothing
end

# [mc_column_matches]: true / false, nothing for a word this runner does not know (the case fails, never skipped)
function mc_column(word)
    gpu, fast = COLUMN.device === :gpu, COLUMN.numeric_mode === :fast
    (word === nothing || word == "any") && return true
    word == "cpu" && return !gpu
    word == "gpu" && return gpu
    word == "identical" && return !fast
    word == "fast" && return fast
    word == "gpu_identical" && return gpu && !fast
    word == "gpu_fast" && return gpu && fast
    word == "gpu_fast_cuda_hip" && return gpu && fast && COLUMN.vendor in (:cuda, :hip)
    return nothing
end

# [mc_case_dir, mc_text]: {case_dir} is $MOJOLEARN_CASE_DIR, else build/capi (relative to the repository root, where
# the cases are replayed)
mc_case_dir() = (d = get(ENV, "MOJOLEARN_CASE_DIR", ""); isempty(d) ? "build/capi" : d)
mc_text(s) = s isa AbstractString ? replace(String(s), "{case_dir}" => mc_case_dir()) : s

# a number of the record (an integer, a float, or the words "inf" / "-inf" / "nan") as Float64
mc_num(x) = x isa AbstractString ? _NUMBER_WORDS[lowercase(x)] : Float64(x)

# a position value sent from 1 (Julia's base): +1 on each value >= 0, -1 (the core's none) as it is
mc_base1(v::Integer) = v >= 0 ? v + 1 : v
mc_base1(v::Bool) = v
mc_base1(v::AbstractFloat) = v >= 0 ? v + 1 : v
mc_base1(v::AbstractArray) = map(mc_base1, v)
mc_base1(v::Tuple) = map(mc_base1, v)
mc_base1(v) = v

# ---- reading an output: the adapter's answer as data [mc_field, mc_element]

const MC_DTYPE_WORDS = Dict{Type,String}(Float32 => "F32", Float64 => "F64", Int32 => "I32", Int64 => "I64",
                                         UInt8 => "U8", UInt32 => "U32", Int8 => "I8", ComplexF32 => "C64",
                                         ComplexF64 => "C128", Bool => "BOOL", Float16 => "F16", Int16 => "I16",
                                         UInt16 => "U16", UInt64 => "U64")

# one output read as data: its dtype word, extents, elements as float64 in the core's row-major order (a complex
# element its (re, im) parts), its texts (a TEXT output), and the value itself (an input of a later call)
struct McField
    dtype::String
    shape::Vector{Int}
    values::Vector{Float64}
    texts::Union{Nothing,Vector{String}}
    raw::Any
end

mc_flat(x::AbstractArray) = ndims(x) <= 1 ? vec(collect(x)) : vec(permutedims(x, ndims(x):-1:1))

function mc_field(x)
    x === nothing && return McField("NONE", Int[], Float64[], nothing, x)
    x isa AbstractString && return McField("TEXT", Int[], Float64[], String[x], x)
    x isa Number && return McField(get(MC_DTYPE_WORDS, typeof(x), string(typeof(x))), Int[], rowmajor(x), nothing, x)
    if x isa AbstractArray{<:Number}
        return McField(get(MC_DTYPE_WORDS, eltype(x), string(eltype(x))), collect(size(x)), rowmajor(x), nothing, x)
    end
    if x isa AbstractArray && !isempty(x) && all(e -> e isa AbstractString, x)
        return McField("TEXT", collect(size(x)), Float64[], String[e for e in mc_flat(x)], x)
    end
    # (a model, a tensor handle, a nested answer: no elements; an expectation of its data fails by its checks)
    return McField(string(typeof(x)), Int[], Float64[], nothing, x)
end

# [mc_read] output `name` of slot `s` ("" its one output): a McField, or nothing with the reason recorded. A method's
# answer of several outputs is a NamedTuple (by name); an answer of one output is that output ("", its manifest name
# and "value" read it, as the C runner's one public field and its *value)
function mc_read(c::McCase, s, name::AbstractString)
    if s isa McAnswer
        v = s.value
        if v isa NamedTuple
            if isempty(name)
                length(v) == 1 && return mc_field(v[1])
                return mc_fail(c, "the call answers $(length(v)) outputs ($(join(keys(v), ", "))): the expectation names one (of)")
            end
            haskey(v, Symbol(name)) && return mc_field(getproperty(v, Symbol(name)))
            return mc_fail(c, "no output $name (the call answers $(join(keys(v), ", ")))")
        end
        return mc_field(v)
    elseif s isa McFields
        i = isempty(name) ? 1 : findfirst(==(name), s.names)
        i === nothing || isempty(s.values) || return mc_field(s.values[i])
    end
    return mc_fail(c, "the call holds no output $(isempty(name) ? "(its one)" : name)")
end

# [mc_read_ref] "$k" or "$k.field" of an earlier call
function mc_read_ref(c::McCase, ref::AbstractString)
    dot = findfirst('.', ref)
    head = dot === nothing ? ref : ref[1:prevind(ref, dot)]
    s = get(c.slots, head, nothing)
    s === nothing && return mc_fail(c, "$ref: no earlier result $head (refused, or never made)")
    return mc_read(c, s, dot === nothing ? "" : ref[nextind(ref, dot):end])
end

# ---- inputs: values, arrays [mc_values, mc_arrays]

# the record's values (normalized: key, kind, number, integer, text, tuple, texts, integers, ref) as keyword pairs;
# `positions` the keys the method marks positions (sent from 1)
function mc_values(c::McCase, list, positions = String[])
    out = Pair{Symbol,Any}[]
    for v in list
        key, kind = String(v["key"]), v["kind"]
        if kind == "estimator"
            s = get(c.slots, v["ref"], nothing)
            s isa McState || throw(McBroken("value $key: $(v["ref"]) is no state of this case"))
            push!(out, Symbol(key) => s.model)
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
        else
            throw(McBroken("a value of kind $kind this runner does not know"))
        end
        push!(out, Symbol(key) => (key in positions ? mc_base1(value) : value))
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

# one array of the record: literal (its dtype's Julia element type, row-major data, BF16 data are bits: no Julia
# type), or "$k.field" (the earlier output as the adapter answered it, its own dtype and shape)
function mc_array(c::McCase, a)
    ref = a["ref"]
    if ref isa AbstractString && !isempty(ref)
        f = mc_read_ref(c, ref)
        f === nothing && throw(McBroken("array $(a["key"]): $ref cannot be read"))
        return f.raw
    end
    dtype, d = a["dtype"], a["data"]
    shape = Int[e for e in a["shape"]]
    dtype == "TEXT" && return String[x for x in d]   # (a vector of texts, shape [n]; no {case_dir} in data, as C)
    dtype == "BF16" && throw(McSkip("array $(a["key"]) is BF16: Julia's Base has no BFloat16 element type to pass"))
    T = get(MC_ARRAY_TYPES, dtype, nothing)
    T === nothing && throw(McBroken("array $(a["key"]): a dtype this runner does not know ($dtype)"))
    data = if T <: Complex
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

# [mc_method] a method call through its Julia function: X, y and sample_weight where the function takes them, the
# declared arrays and the values by keyword
function mc_method(c::McCase, on::McState, method::String, call)
    slot = get(MC_SLOTS, (on.cls, method), nothing)
    plain = get(MC_FUNCTIONS, (on.cls, method), nothing)
    f = plain === nothing ? mc_function(on.model, method) : plain[1]
    f === nothing && throw(McSkip("$(on.cls).$method: Julia offers no function of that name for the model " *
                                  "(a call by an unknown name cannot be written)"))
    classes = call["classes"]
    classes in (0, -1) || throw(McSkip("a fit's classes word $classes: Julia's fit! sends the class word itself"))
    kw = mc_values(c, call["values"], slot === nothing ? String[] : slot.position_params)
    X, y, w = nothing, nothing, nothing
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
            push!(kw, Symbol(a["key"]) => v)
        end
    end
    if plain === nothing
        X === nothing || push!(kw, :X => X)
        y === nothing || push!(kw, :y => y)
        w === nothing || push!(kw, :sample_weight => w)
        return f(on.model; kw...)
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

# [mc_make] a state of `cls` by the package's constructor; construct values as the E records' (positions from 1)
function mc_make(c::McCase, cls::AbstractString, construct)
    _served(cls) || throw(McSkip("estimator $cls is not offered in Julia (no constructor in estimators_generated.jl)"))
    T = Estimator{Symbol(cls)}
    positions = String[String(p) for p in Mojolearn._position_params(T)]
    params = Pair{Symbol,Any}[]
    for (k, v) in named_values(construct)
        v = mc_text(v)
        push!(params, k => (String(k) in positions ? mc_base1(v) : v))
    end
    return T(; params...)
end

# f() and its error: (answer, nothing) or (nothing, err); a McSkip or a McBroken passes through
function mc_try(f)
    try
        return f(), nothing
    catch err
        (err isa McSkip || err isa McBroken) && rethrow()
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

# [mc_check_refusal] the error against refusal `r` (match text / prefix / contains / not_contains / any). Only the
# core's refusal (a MojolearnError) counts: any other error is the runner's or the adapter's, and fails.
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
    good || mc_fail(c, "refused with\n  got:  $got\n  want ($match): $want")
    return nothing
end

# ---- the expectations [mc_close, mc_expect]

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

function mc_expect(c::McCase, s, x)
    here = mc_column(x["column"])
    here === nothing && return mc_fail(c, "an expectation's column word this runner does not know: $(x["column"])")
    here || return nothing
    of = String(x["of"])
    tol, rtol, absolute = mc_num(x["tolerance"]), mc_num(x["rtol"]), x["abs"] === true
    shift = get(x, "positions", false) === true
    want_of(v) = (w = mc_num(v); shift ? mc_base1(w) : w)
    what = isempty(of) ? "its output" : of
    f = mc_read(c, s, of)
    f === nothing && return nothing
    if haskey(x, "dtype") && f.dtype != x["dtype"]
        mc_fail(c, "$what: dtype $(f.dtype), expected $(x["dtype"])")
    end
    if haskey(x, "shape") && f.shape != Int[e for e in x["shape"]]
        mc_fail(c, "$what: shape $(f.shape) differs from the expected shape $(x["shape"])")
    end
    if haskey(x, "text") && (f.texts === nothing || isempty(f.texts) || f.texts[1] != x["text"])
        mc_fail(c, "$what: text\n  got:  $(f.texts === nothing || isempty(f.texts) ? "(no text)" : f.texts[1])\n  want: $(x["text"])")
    end
    for (key, neg) in (("contains", false), ("not_contains", true))
        haskey(x, key) || continue
        t = mc_joined(f)
        for p in x[key]
            has = t !== nothing && occursin(p, t)
            has == neg && mc_fail(c, "$what: the text $(neg ? "holds" : "lacks") \"$p\": $(t === nothing ? "(no text)" :
                                                                                        first(t, 600))")
        end
    end
    if haskey(x, "values")
        want = Float64[want_of(v) for v in x["values"]]
        length(f.values) == length(want) ||
            mc_fail(c, "$what: $(length(f.values)) elements, expected $(length(want))")
        for i in 1:min(length(f.values), length(want))
            mc_close(f.values[i], want[i], tol, rtol, absolute) ||
                mc_fail(c, "$what[$(i - 1)] = $(f.values[i]), expected $(want[i]) (tolerance $tol, rtol $rtol" *
                           "$(absolute ? ", sign-free" : ""))")
        end
    end
    for (key, differ) in (("same_as", false), ("differs_from", true))
        haskey(x, key) || continue
        g = mc_read_ref(c, x[key])
        g === nothing && continue
        same = length(g.values) == length(f.values) && (f.texts === nothing) == (g.texts === nothing)
        same && f.texts !== nothing && (same = f.texts == g.texts)
        if same && f.texts === nothing
            for i in eachindex(f.values)
                mc_close(f.values[i], g.values[i], differ ? 0.0 : tol, differ ? 0.0 : rtol, absolute) ||
                    (same = false; break)
            end
        end
        same == differ && mc_fail(c, "$what $(differ ? "is the same as" : "differs from") $(x[key])")
    end
    if haskey(x, "finite")
        i = findfirst(v -> !isfinite(v), f.values)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(f.values[i]) is not finite")
    end
    if haskey(x, "range")
        lo, hi = mc_num(x["range"][1]), mc_num(x["range"][2])
        i = findfirst(v -> !(v >= lo && v <= hi), f.values)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(f.values[i]) is outside [$lo, $hi]")
    end
    if haskey(x, "rows_sum")
        want = mc_num(x["rows_sum"])
        rows = length(f.shape) == 2 ? f.shape[1] : 1
        cols = rows > 0 && !isempty(f.values) ? length(f.values) ÷ rows : 0
        for i in 0:rows-1
            sum_i = 0.0
            for j in 1:cols
                sum_i += f.values[i * cols + j]
            end
            abs(sum_i - want) <= tol + rtol * abs(want) ||
                mc_fail(c, "$what row $i sums to $sum_i, expected $want (tolerance $tol, rtol $rtol)")
        end
    end
    if haskey(x, "monotone")
        up = x["monotone"] == "up"
        i = findfirst(k -> up ? f.values[k] < f.values[k-1] : f.values[k] > f.values[k-1], 2:length(f.values))
        i === nothing || mc_fail(c, "$what is not monotone $(x["monotone"]) at $i")
    end
    if haskey(x, "in_set")
        set = Float64[want_of(v) for v in x["in_set"]]
        i = findfirst(v -> !any(w -> mc_close(v, w, tol, rtol, absolute), set), f.values)
        i === nothing || mc_fail(c, "$what[$(i - 1)] = $(f.values[i]) is in none of the expected values")
    end
    return nothing
end

# ---- one call of the case [mc_call]

function mc_call(c::McCase, call)
    op, name, on_name, as = String(call["op"]), String(call["name"]), String(call["on"]), String(call["as"])
    c.op = op
    on = nothing
    if op != "make" && op != "load"
        on = get(c.slots, on_name, nothing)
        on isa McState || return mc_fail(c, "on $on_name: no such state (refused, or never made)")
    end
    answer, err = nothing, nothing
    if op == "method"
        answer, err = mc_try(() -> McAnswer(mc_method(c, on, name, call)))
    elseif op == "attribute"
        answer, err = mc_try(() -> McFields([name], Any[attribute(on.model, name)], nothing, ""))
    elseif op == "digest"
        answer, err = mc_try(() -> McFields(["digest"], Any[fitted_digest(on.model)], nothing, ""))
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
        answer, err = mc_try(() -> McState(mc_make(c, name, call["construct"]), name))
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
    if refusal !== nothing
        mc_check_refusal(c, err, refusal)
    elseif err !== nothing
        mc_fail(c, "$(isempty(name) ? op : name) refused: $(mc_words(err))")
    else
        for x in call["expect"]
            mc_expect(c, answer, x)
        end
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
            write(path, String(f["text"]))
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
    empty!(c.slots)
    return nothing
end

# one M record: (case, :replayed | :column (another column's) | the reason it is SKIPPED)
function mc_run_case(r)
    c = McCase(String(r["lane"]), String(r["name"]), -1, "make", Dict{String,Any}(), String[])
    here = mc_column(r["column"])
    if here === nothing
        mc_fail(c, "a column word this runner does not know: $(r["column"])")
        return c, :replayed
    end
    here || return c, :column
    try
        mc_files(c, r["files"]) || return c, :replayed
        est = r["estimator"]
        if est !== nothing
            model, err = mc_try(() -> mc_make(c, est, r["construct"]))
            model === nothing || (c.slots["\$self"] = McState(model, est))
            refusal = mc_refusal_here(r["refusal"])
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
