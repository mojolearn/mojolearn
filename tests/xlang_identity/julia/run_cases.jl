# SPDX-License-Identifier: Apache-2.0
# THE JULIA RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane xlang-identity; contract:
# verification/records/cross_language_identity/README.md). Every case is made through the generated Julia constructors
# (julia/Mojolearn.jl/src/estimators_generated.jl: `Mojolearn.Ridge(; alpha = ...)`, `fit!`, `predict`,
# `fit_transform!`, `attribute`), with Julia's own column-major matrices; each output is written in the case's dtype,
# ROW-major (a matrix is transposed back, so the bytes compare with the row-major languages), to
# <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the error's text.
#
#     julia --project=julia/Mojolearn.jl tests/xlang_identity/julia/run_cases.jl <cases_dir> <out_dir>
#
# The cases are cases_generated.jl (tools/ops/gen_xlang_identity.py). Serial by nature: eight small fits.
using Mojolearn

include(joinpath(@__DIR__, "cases_generated.jl"))

const XL_TYPES = Dict("F32" => Float32, "F64" => Float64, "I32" => Int32, "I64" => Int64)

function xl_load(dir, a)
    T = XL_TYPES[a.dtype]
    v = Vector{T}(undef, prod(a.shape))
    open(io -> read!(io, v), joinpath(dir, a.file))
    v = ltoh.(v)
    # a row-major rows x cols file read as cols x rows, then transposed: Julia's n x d matrix of the same values
    return length(a.shape) == 2 ? permutedims(reshape(v, a.shape[2], a.shape[1])) : v
end

# The values in row-major order: a matrix transposed back, a vector as it is, a number as one value.
xl_rowmajor(v::AbstractMatrix) = vec(permutedims(v))
xl_rowmajor(v::AbstractVector) = collect(v)
xl_rowmajor(v::Number) = [v]

xl_eltype(v::AbstractArray) = eltype(v)
xl_eltype(v::Number) = typeof(v)

# The words as the core answered them: the element type the generated method or `attribute` returns must BE the case's
# dtype (never converted here: a float32 widened and narrowed back, or a float read as an integer, would hide what the
# core answered); another element type fails the case, in words.
function xl_put(out, id, name, value, dtype)
    T = XL_TYPES[dtype]
    xl_eltype(value) === T || error("xlang_julia: $(id).$(name): Julia returns $(xl_eltype(value)), cases.json says $(dtype)")
    vals = Vector{T}(xl_rowmajor(value))
    open(io -> write(io, htol.(vals)), joinpath(out, "$(id).$(name).bin"), "w")
end

xl_method(name) = name == "fit_transform" ? Mojolearn.fit_transform! : getfield(Mojolearn, Symbol(name))

function xl_run(c, inputs, out)
    model = getfield(Mojolearn, Symbol(c.estimator))(; c.params...)
    X = inputs[c.fit.X]
    y = c.fit.y === nothing ? nothing : inputs[c.fit.y]
    has_fit_output = any(o -> o.fit, c.outputs)
    if !has_fit_output
        y === nothing ? Mojolearn.fit!(model, X) : Mojolearn.fit!(model, X, y)
    end
    for o in c.outputs
        value = if o.fit
            y === nothing ? xl_method(o.method)(model, X) : xl_method(o.method)(model, X, y)
        elseif o.method !== nothing
            xl_method(o.method)(model, inputs[o.X])
        else
            Mojolearn.attribute(model, o.attribute)
        end
        xl_put(out, c.id, o.name, value, o.dtype)
    end
    return nothing
end

# thin3-g2 (thin2-core item 6, cases.json "digests"): a digest(value) case's value as Julia holds it, from its tagged
# literal (cases_generated.jl `XL_DIGESTS`: each node `(tag, payload)`): a dict a NamedTuple in the GIVEN key order (the
# packer's DICT; never a Dict, whose order is not the given one), a list a Vector{Any}, a tuple a Tuple, a text a String
# (a NUL byte kept: the TEXT leaf carries its length), an int an Int64, a float a Float64, a bool a Bool, a none
# `nothing`.
function xl_value(t)
    tag, v = t
    tag === :dict && return NamedTuple{Tuple(Symbol(first(e)) for e in v)}(Tuple(xl_value(last(e)) for e in v))
    tag === :list && return Any[xl_value(e) for e in v]
    tag === :tuple && return Tuple(xl_value(e) for e in v)
    tag === :text && return String(v)
    tag === :int && return Int64(v)
    tag === :float && return Float64(v)
    tag === :bool && return Bool(v)
    tag === :none && return nothing
    error("xlang_julia: a digest value node of tag $(tag)")
end

# digest(value) through the generated Julia function (one TREE sent; the core writes the structure text and hashes it):
# its answer is the JSON text of the 64 lower-case hex digits (Julia parses no JSON: the quotes are taken off here),
# written as their ASCII bytes to <out_dir>/<id>.digest.bin.
function xl_digest(d, out)
    text = Mojolearn.digest(xl_value(d.value))
    h = text isa AbstractString ? String(strip(text, '"')) : text
    (h isa String && length(h) == 64 && all(c -> c in "0123456789abcdef", h)) ||
        error("xlang_julia: $(d.id): digest answered $(repr(text)), not 64 hex digits")
    write(joinpath(out, "$(d.id).digest.bin"), codeunits(h))
    return nothing
end

function main(args)
    length(args) == 2 || (println(stderr, "usage: run_cases.jl <cases_dir> <out_dir>"); exit(2))
    dir, out = args
    inputs = Dict(name => xl_load(dir, a) for (name, a) in XL_ARRAYS)
    failures = 0
    for c in XL_CASES
        status = "ok"
        try
            xl_run(c, inputs, out)
        catch e
            status = sprint(showerror, e)
            failures += 1
        end
        write(joinpath(out, "$(c.id).status"), status)
        println("xlang_julia: ", c.id, " ", status == "ok" ? "ok" : "FAILED")
    end
    # (the digest(value) cases: cases_generated.jl's XL_DIGESTS, written by tools/ops/gen_xlang_identity.py)
    for d in (isdefined(Main, :XL_DIGESTS) ? getfield(Main, :XL_DIGESTS) : ())
        status = "ok"
        try
            xl_digest(d, out)
        catch e
            status = sprint(showerror, e)
            failures += 1
        end
        write(joinpath(out, "$(d.id).status"), status)
        println("xlang_julia: ", d.id, " ", status == "ok" ? "ok" : "FAILED")
    end
    exit(failures > 0 ? 1 : 0)
end

main(ARGS)
