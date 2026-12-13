# SPDX-License-Identifier: Apache-2.0
#
# The testsets of Pkg.test() (test/runtests.jl includes this file inside its one outer testset; lane r8-jrlo: was
# runtests.jl itself) of the Julia adapter: replays the language-neutral conformance cases (src/capi/tests/conformance.cases, the
# one case file every language reads, MOJOLEARN_CASES to name another), then the runtime's own
# cases (handle release, error text, the copy rule, attributes, parameters, save / restore, nested estimators).
# Needs the core library: MOJOLEARN_LIB_DIR and MOJOLEARN_RUNTIME_LIB_DIR (see the README).
#
# Parallel by process: the Test stdlib records results per task and is not safe to drive from several threads, and the
# C library runs every family without MOJOLEARN_GIL_FREE one operation at a time per process, so the parallel unit is
# a Julia PROCESS: runtests.jl runs this file once per shard at once (SHARD / NSHARDS below; box job cpc1-0084 took
# 1414 s in one process, every case serial).

using Test
using Mojolearn
using Mojolearn: Estimator, MojolearnError

# ---- THE ONE CONFORMANCE CASE FILE (lane adapters-thin, Layer 3; tools/ops/conformance_cases.py writes it): every
# record of src/capi/tests/conformance.cases (or the file MOJOLEARN_CASES names: the sabotage copy) read by the small
# parser below and laid out as the Julia values the replay takes (FIXTURES, CASES, SKIPPED, NESTED_PARAMS, SPLIT_CASES,
# FUNCTION_CASES). The skips are this runner's (the rules julia_template.py applied before: SKIP_RULES); the counts are
# printed and checked against the file's header. (Deleted: test/conformance_generated.jl and its template emitters.)

# The value of one record: its pre-order tokens (n, t, f, i<int>, d<float>, s<text>, a<n>, o<n> then k<key> / value)
function _case_unescape(s::AbstractString)
    occursin('\\', s) || return String(s)
    io, i, b = IOBuffer(), 1, codeunits(s)
    while i <= length(b)  # driver-loop: over one token's bytes
        if b[i] == UInt8('\\') && i < length(b)
            c = Char(b[i + 1])
            if c == 'x'
                write(io, parse(UInt8, String(b[i+2:i+3]); base = 16)); i += 4; continue
            end
            write(io, c == 't' ? '\t' : c == 'n' ? '\n' : c == 'r' ? '\r' : c); i += 2
        else
            write(io, b[i]); i += 1
        end
    end
    return String(take!(io))
end

function _case_value(toks::Vector{SubString{String}}, at::Ref{Int})
    t = toks[at[]]; at[] += 1
    c, rest = t[1], SubString(t, 2)
    c == 'n' && return nothing
    c == 't' && return true
    c == 'f' && return false
    c == 'i' && return something(tryparse(Int64, rest), parse(BigInt, rest))
    c == 'd' && return parse(Float64, rest)
    c == 's' && return _case_unescape(rest)
    if c == 'a'
        return Any[_case_value(toks, at) for _ in 1:parse(Int, rest)]
    elseif c == 'o'
        d = Dict{String,Any}()
        for _ in 1:parse(Int, rest)
            k = toks[at[]]; at[] += 1
            d[_case_unescape(SubString(k, 2))] = _case_value(toks, at)
        end
        return d
    end
    error("conformance.cases: the token $(repr(t)) is no value")
end

function _read_cases(path::AbstractString)
    records = Dict{String,Vector{Any}}(k => Any[] for k in ("F", "E", "S", "V", "X", "M"))
    counts, hash = Dict{String,Int}(), Int64(0)
    for line in eachline(path)  # driver-loop: over the file's records
        isempty(line) && continue
        if startswith(line, '#')
            w = split(line)
            length(w) >= 4 && w[2] == "count" && (counts[String(w[3])] = parse(Int, w[4]))
            length(w) >= 3 && w[2] == "schema_hash" && (hash = parse(Int64, w[3]))
            continue
        end
        toks = split(line, '\t')
        # (a record kind this runner does not know is an error naming it: a future kind is never skipped silently)
        haskey(records, toks[1]) || error("conformance.cases: a record of kind $(repr(toks[1])), which this runner does not know")
        push!(records[String(toks[1])], _case_value(toks, Ref(2)))
    end
    return records, counts, hash
end

const CASES_PATH = get(ENV, "MOJOLEARN_CASES",
                       normpath(joinpath(@__DIR__, "..", "..", "..", "src", "capi", "tests", "conformance.cases")))
const _RECORDS, _COUNTS, CONFORMANCE_SCHEMA_HASH = _read_cases(CASES_PATH)

# THE PARALLEL PLAN (hard rule, wave 5: box job cpc1-0084 ran this file in one process for 1414 s, every other adapter
# far less). runtests.jl runs this file in NSHARDS processes at once, MOJOLEARN_JL_SHARD = "<shard>/<NSHARDS>": the
# independent units (each conformance case, each public function, each member record) are dealt round-robin, `mine`,
# and every other testset (seconds in all) runs in shard 0 alone, `LIGHT`. One process ("0/1") runs everything.
const SHARD, NSHARDS = let s = split(get(ENV, "MOJOLEARN_JL_SHARD", "0/1"), '/')
    (parse(Int, s[1]), parse(Int, s[2]))
end
mine(k::Integer) = (k - 1) % NSHARDS == SHARD
const LIGHT = SHARD == 0

# THE ONE COMPARABLE UNIT (wave50-cross.md T1 / C2; lane w51-adapters): `CONFORMANCE replayed R failed F`, printed ONCE
# by each process (runtests.jl, at its end, success or failure; the shards replay disjoint cases, so the summary's sum
# is the adapter's). R = the shared cases this process replayed (an E record by its estimator, an F record by its
# function, an S record, an M case), each counted once however many testsets replay it; F = those with a failure.
# `conf_at(id)` opens a case: it closes the open one (failed when the testset it ran in holds more Fail / Error results
# than when it opened; the testset object is kept, so a case whose testset ended on an error is closed against it) and
# notes the testset's count. Counting is per case, never per element.
const CONF_IDS = Set{String}()
const CONF_BAD = Set{String}()
const CONF_OPEN = Ref{Any}(nothing)  # (id, testset, its bad count when the case opened)
conf_bad_count(ts) = ts isa Test.DefaultTestSet ?
    sum((conf_bad_count(r) for r in ts.results); init = 0) : Int(ts isa Test.Fail || ts isa Test.Error)
function conf_close()
    o = CONF_OPEN[]
    o === nothing && return
    conf_bad_count(o[2]) > o[3] && push!(CONF_BAD, o[1])
    CONF_OPEN[] = nothing
end
function conf_at(id::AbstractString)
    conf_close()
    ts = Test.get_testset()
    push!(CONF_IDS, String(id))
    CONF_OPEN[] = (String(id), ts, conf_bad_count(ts))
end
function conf_report()
    conf_close()
    println("CONFORMANCE replayed $(length(CONF_IDS)) failed $(length(CONF_BAD))")
end

# THIS RUNNER'S SKIP RULES (each was a rule of julia_template.py's conformance emitters): the skip kinds of
# gen_member_schema.py whose estimator has no case (WHOLE_SKIPS: c_pending / unrouted the core refuses by name, spec,
# nested, own_smoke); an estimator Julia does not offer (julia_offered: no generated constructor); a value Julia cannot
# pass as its kind (plan.stated_value through case_value: "LEFT"); a case array of a dtype with no Julia type (BF16)
const WHOLE_SKIPS = ("c_pending", "unrouted", "spec", "nested", "own_smoke")
const SKIPPED_COUNT = Ref(0)
_served(name) = !occursin('.', name) && hasmethod(Estimator{Symbol(name)}, Tuple{})

# a stated value as the Julia value of its kind (plan.stated_value: a text "3" of kind int is 3), or throws
const _NUMBER_WORDS = Dict("inf" => Inf, "+inf" => Inf, "-inf" => -Inf, "nan" => NaN)
# (`cols`: an array value's stated width, the record's "cols"; wave 23, box job cpc1-0095: SVGP's inducing_points of
# 0 x 3, `"value": [], "cols": 3`, went as a vector of length 0 and the core answered "must be 2-D, got 1-D shape (0,)"
# where the case states its emptiness refusal of shape (0, 3); a flat value with a width is its rows, row-major)
function case_value(kind, value, cols::Integer = 0)
    kind in ("None", "none") && return nothing
    if kind == "array" && value isa AbstractVector && cols > 0 && (isempty(value) || !(value[1] isa AbstractVector))
        length(value) % cols == 0 || error("the stated array of $(length(value)) values is no rows of $cols")
        return permutedims(reshape(Float64[_case_num(x) for x in value], cols, length(value) ÷ cols))
    end
    if kind == "int"
        value isa Integer && !(value isa Bool) && return Int64(value)
        value isa AbstractFloat && isfinite(value) && value == round(value) && return Int64(value)
        value isa AbstractString && return parse(Int64, strip(value))
    elseif kind == "float"
        value isa Real && !(value isa Bool) && return Float64(value)
        value isa AbstractString && return get(_NUMBER_WORDS, lowercase(strip(value)), nothing) !== nothing ?
                                           _NUMBER_WORDS[lowercase(strip(value))] : parse(Float64, strip(value))
    elseif kind == "bool"
        value isa Bool && return value
        value isa Real && value in (0, 1) && return value == 1
        value isa AbstractString && lowercase(strip(value)) in ("true", "1", "yes", "false", "0", "no") &&
            return lowercase(strip(value)) in ("true", "1", "yes")
    elseif kind == "str"
        value isa AbstractString && return String(value)
    elseif kind == "numbers"
        value isa AbstractVector && return Tuple(_case_num(x) for x in value)
    elseif kind == "texts"
        value isa AbstractVector && return String[x for x in value]
    elseif kind == "integers"
        value isa AbstractVector && return Int64[x for x in value]
    elseif kind == "array" && value isa AbstractVector
        if !isempty(value) && value[1] isa AbstractVector
            rows, width = length(value), length(value[1])
            return permutedims(reshape(Float64[_case_num(x) for row in value for x in row], width, rows))
        end
        return Float64[_case_num(x) for x in value]
    end
    error("the stated value $(repr(value)) is no $kind")
end
# (wave 2, as the Go case reader's isNumber: an element written as the text inf / -inf / nan is that number; GEE's endog
# with "nan" was a MethodError converting a String, py250_gee_refusals call 6)
_case_num(x) = x isa AbstractString ? _NUMBER_WORDS[lowercase(strip(x))] : Float64(x)
named_values(list) = Pair{Symbol,Any}[Symbol(c["param"]) => case_value(c["kind"], get(c, "value", nothing),
                                                                       get(c, "cols", 0))
                                      for c in (list === nothing ? Any[] : list)]
# a position value of a case (0-based, the C reference's) as a Julia caller gives it: from 1 (+1 on each value >= 0;
# -1, the core's none, as it is). Lane thin9-g2 (mrun2-g2's doubt): the function's position params are sent from 1, as
# the member cases' `function` calls send them; the core takes them from 1 by "__index_base__" (core10). The replay
# sent them as given, 0-based, which the core then read one lower. (Wave 17: the member cases' runner uses it too, and
# so do the estimator records' construct values: ExperimentalTwoLevelFeatureFreq's sources [0, 1] went as 0-based and
# the core read [-1, 0], "sources [-1, 0] outside 3 features".)
case_base1(v::Bool) = v
case_base1(v::Real) = v >= 0 ? v + 1 : v
case_base1(v::Union{AbstractArray,Tuple}) = map(case_base1, v)
case_base1(v) = v
# a record's values with its position params (the class's `_position_params`) from 1
from1(values, positions) = Pair{Symbol,Any}[String(k) in positions ? k => case_base1(v) : k => v for (k, v) in values]

# a fixture as the NamedTuple the replay reads (rows, cols, row-major x, y, y_codes; any other field as read)
function _fixture(fx)
    base = (rows = Int(get(fx, "rows", 0)), cols = Int(get(fx, "cols", 0)), x = Float64[v for v in get(fx, "x", Any[])],
            y = Float64[v for v in get(fx, "y", Any[])], y_codes = Int32[v for v in get(fx, "y_codes", Any[])])
    extra = [Symbol(k) => (v isa AbstractVector && all(e -> e isa Real, v) ? [e for e in v] : v)
             for (k, v) in fx if !(k in ("rows", "cols", "x", "y", "y_codes"))]
    return merge(base, (; extra...))
end

const FIXTURES = Dict{String,Any}(k => _fixture(v) for (k, v) in only(_RECORDS["F"]))
const SKIPPED = Pair{String,String}[]
const SEQUENCE_FITS = Set(s.estimator for s in Mojolearn._METHODS if s.name == "fit" && (s.inputs & Mojolearn._INPUT.x3) != 0)
const CASES = Any[]
for e in _RECORDS["E"]  # driver-loop: over the estimator records (once, at load)
    name = e["name"]
    skip_kind = get(e, "skip", nothing)
    if skip_kind !== nothing && skip_kind in WHOLE_SKIPS
        push!(SKIPPED, name => skip_kind); continue
    end
    if !_served(name)
        push!(SKIPPED, name => "not offered in Julia (see estimators_generated.jl)"); continue
    end
    positions = String[String(p) for p in Mojolearn._position_params(Estimator{Symbol(name)})]
    construct, keywords = try
        from1(named_values(get(e, "construct", Any[])), positions), named_values(get(e, "fit_keywords", nothing))
    catch why
        push!(SKIPPED, name => "LEFT: a construct or fit keyword value Julia cannot pass: $(sprint(showerror, why))")
        continue
    end
    r = get(e, "refusal", nothing)
    value = nothing
    if r !== nothing
        try
            value = case_value(r["kind"], get(r, "value", nothing))
            r["param"] in positions && (value = case_base1(value))
        catch
            r = nothing  # (a refusal value Julia cannot pass: the case replays without it, as the template's LEFT)
        end
    end
    dev, md = get(e, "device", nothing), get(e, "mode", nothing)
    push!(CASES, (estimator = name, fixture = get(e, "fixture", "shared"), sequence_input = name in SEQUENCE_FITS,
                  param = r === nothing ? nothing : r["param"], value = value,
                  stage = r === nothing ? nothing : get(r, "stage", ""), text = r === nothing ? nothing : get(r, "text", ""),
                  construct = construct, fit_keywords = keywords,
                  before_fit = get(e, "before_fit", nothing) === nothing ? nothing : e["before_fit_method"],
                  unknown_keyword = get(e, "unknown_keyword", ""), labels = get(e, "labels", false) === true,
                  targets = Int(get(e, "targets", 0)), digest = get(e, "digest", false) === true,
                  fit_form = get(e, "fit_form", "xy"), gpu_only = get(e, "gpu_only", false) === true,
                  device = dev === nothing ? nothing : (param = dev["param"], stage = dev["stage"],
                                                        on_cpu = dev["on_cpu"]["text"], on_gpu = dev["on_gpu"]["text"],
                                                        on_gpu_served = get(dev["on_gpu"], "served", false) === true),
                  mode = md === nothing ? nothing : (param = md["param"], stage = md["stage"],
                                                     on_fast = md["on_fast"]["text"])))
end
SKIPPED_COUNT[] += length(SKIPPED)

# the estimators with a nested-estimator parameter (pass 3, spec 3.3): the runtime's handle path is replayed on them
const NESTED_PARAMS = Tuple{String,String}[(c.estimator, p) for c in CASES
                                           for (p, r) in Mojolearn._readings(Estimator{Symbol(c.estimator)})
                                           if r in ("estimator", "estimator_list")]

# capi/tests/conformance.cases "split_outputs" (S records; THE LIST FORM's cases): x and y row-major as stated
const SPLIT_CASES = Any[]
for c in _RECORDS["S"]
    nested = get(c, "nested", nothing)
    if !_served(c["estimator"]) || (nested !== nothing && !_served(nested["estimator"]))
        SKIPPED_COUNT[] += 1; continue
    end
    push!(SPLIT_CASES, (estimator = c["estimator"], method = c["method"], rows = Int(c["rows"]), cols = Int(c["cols"]),
                        outputs = Int(c["outputs"]), counts = Int64[k for k in c["counts"]],
                        nested = nested === nothing ? nothing : (nested["param"], nested["estimator"]),
                        whole = get(c, "whole", true) === true, x = Float64[v for v in c["x"]],
                        y = Float64[v for v in c["y"]]))
end

# a function case's array (row-major data, rank by "shape") as the Julia array the runtime passes
const CASE_ARRAY_TYPES = Dict("F32" => Float32, "F64" => Float64, "I32" => Int32, "I64" => Int64, "U8" => UInt8,
                              "U32" => UInt32, "I8" => Int8,
                              # w12-audit (conformance_cases.py DTYPES "F16", the Go / Rust / Lean / C++ / Mojo rule): a
                              # float16 array is written as its VALUES; Float16(::Float64) rounds each once, to nearest
                              # even (no Float32 step), and the runtime passes the eltype as MOJOLEARN_DTYPE_F16
                              "F16" => Float16)
function case_array(a)
    dtype, d = a["dtype"], get(a, "data", Any[])
    if dtype == "TEXT"
        return String[x for x in d]
    elseif dtype in ("C64", "C128")
        T = dtype == "C64" ? ComplexF32 : ComplexF64
        data = T[complex(case_value("float", d[i]), case_value("float", d[i+1])) for i in 1:2:length(d)]
    elseif dtype == "DATETIME_NS"
        # lane arrow-y: int64 nanoseconds since the epoch as Julia's DateTimes (the runtime describes them; the core
        # makes the nanoseconds); a DateTime holds milliseconds, so a finer instant has no Julia form
        all(x -> Int64(x) % 1_000_000 == 0, d) || error("a DATETIME_NS case array finer than milliseconds has no Julia form")
        epoch = Mojolearn.Dates.unix2datetime(0)
        data = Mojolearn.Dates.DateTime[epoch + Mojolearn.Dates.Millisecond(div(Int64(x), 1_000_000)) for x in d]
    elseif dtype == "BOOL"
        # lane r8-cpp-rust: a Bool array (one byte 0 / 1 each; the runtime describes it as MOJOLEARN_DTYPE_BOOL)
        data = Bool[x != 0 for x in d]
    elseif dtype == "BF16"
        # lane r8-cpp-rust: the case's integers are the raw bits; Julia 1.11+ has Core.BFloat16 (the runtime's
        # `_is_bf16` eltype), earlier Julia has no bfloat16 eltype to hand
        isdefined(Core, :BFloat16) || error("a BF16 case array has no Julia form before Julia 1.11 (Core.BFloat16)")
        data = reinterpret(getfield(Core, :BFloat16), UInt16[UInt16(x) for x in d])
        data = collect(data)
    else
        T = get(CASE_ARRAY_TYPES, dtype, nothing)
        T === nothing && error("a case array of dtype $dtype has no Julia form")
        data = T[T <: Integer ? T(x) : T(case_value("float", x)) for x in d]
    end
    shape = get(a, "shape", nothing)
    # (wave 5: a case's own shape of one extent is a Vector, whatever its rows / cols say: pretokenize's data, shape
    # [11] with rows 11 and cols 1, was an 11 x 1 Matrix the core refused 'data must be 1-dimensional')
    shape isa AbstractVector && length(shape) == 1 && return data
    if shape isa AbstractVector && length(shape) != 2
        isempty(shape) && return fill(data[1])
        return PermutedDimsArray(reshape(data, reverse(Int.(shape))...), Tuple(length(shape):-1:1))
    end
    rows, cols = shape isa AbstractVector && length(shape) == 2 ? (shape[1], shape[2]) :
                 (get(a, "rows", 0), get(a, "cols", 0))
    return cols == 0 ? data : permutedims(reshape(data, Int(cols), Int(rows)))
end
# THE BLOCK ARRAYS BY KEY (one rule for the function cases, the member cases' methods, named fits and functions): each
# key once, in the record's order; a key repeated in the record (a list's items: MultiLabelBinarizer's label sets, one
# entry "y" per sample) or the name of a VARIADIC declared array (`variadic`) is the Vector{Any} of its arrays in order,
# any other key its one array. (Wave 17: folds case_arrays' and mc_public_function's two copies of the rule.)
function block_items(pairs::Vector{Pair{Symbol,Any}}, variadic = ())
    lists = Pair{Symbol,Vector{Any}}[]
    for (k, v) in pairs  # driver-loop: over a call's arrays (a handful)
        i = findfirst(p -> p.first === k, lists)
        i === nothing ? push!(lists, k => Any[v]) : push!(lists[i].second, v)
    end
    return Pair{Symbol,Any}[k => (length(vs) == 1 && !(String(k) in variadic) ? vs[1] : vs) for (k, vs) in lists]
end
case_arrays(arrays) = block_items(Pair{Symbol,Any}[Symbol(a["key"]) => case_array(a) for a in arrays])
function case_named(v)
    kind = v["kind"]
    kind == "numbers" && return Symbol(v["key"]) => Tuple(Float64(x) for x in get(v, "tuple", Any[]))
    field = Dict("int" => "integer", "float" => "number", "bool" => "integer", "str" => "text", "texts" => "texts",
                 "integers" => "integers")
    haskey(field, kind) || kind == "None" || error("a case value of kind $kind has no Julia form")
    raw = kind == "None" ? nothing : get(v, field[kind], nothing)
    raw === nothing && kind in ("int", "bool") && (raw = get(v, "number", 0))
    raw === nothing && kind in ("float", "str") && (raw = kind == "float" ? 0.0 : "")
    return Symbol(v["key"]) => case_value(kind, raw)
end
function function_case(c, positions, position_params = String[])
    expect = Any[]
    for x in get(c, "expect", Any[])
        # an output of positions is expected 1-based (plan.expected_values: Julia sends base 1, the core adds it); the
        # core's "no position" is -1 in every base (decided item 4), not shifted
        # (wave 5: a nested item of a position output, train.0 / members.1, is positions too: its output's name is the
        # part before the first dot; default_folds' 30 and butina's mismatches expected them 0-based)
        # (and an expected -0.0 stays -0.0: `e + 0` made it +0.0, signal.cwt's 16 negative-zero coefs failed bit for bit)
        pos = String(first(split(x["name"], '.'))) in positions
        vals = Float64[(e = case_value("float", v); pos && e >= 0 ? e + 1 : e) for v in get(x, "values", Any[])]
        nt = (name = x["name"], values = vals, tolerance = Float64(get(x, "tolerance", 0)))
        get(x, "text", nothing) isa AbstractString && (nt = merge(nt, (text = x["text"],)))
        # lane mrun2-g2 (cases2: function_smoke.c's econtains): a substring the TEXT output holds
        get(x, "contains", nothing) isa AbstractString && (nt = merge(nt, (contains = x["contains"],)))
        get(x, "dtype", nothing) isa AbstractString && (nt = merge(nt, (dtype = x["dtype"],)))
        get(x, "shape", nothing) isa AbstractVector && (nt = merge(nt, (shape = Int64[n for n in x["shape"]],)))
        push!(expect, nt)
    end
    named = Pair{Symbol,Any}[case_named(v) for v in get(c, "values", Any[])]
    named = Pair{Symbol,Any}[String(first(p)) in position_params ? first(p) => case_base1(last(p)) : p for p in named]
    return (source = get(c, "source", ""), values = named,
            arrays = case_arrays(get(c, "arrays", Any[])), expect = expect,
            refusal = get(c, "refusal", nothing) isa AbstractString ? c["refusal"] : nothing,
            column = get(c, "column", nothing))
end
const FUNCTION_CASES = Any[]
for f in _RECORDS["X"]
    path = f["function"]
    fskip = get(f, "skip", nothing)
    slot_i = findfirst(s -> s.path == path, Mojolearn._FUNCTIONS)
    positions = slot_i === nothing ? String[] : Mojolearn._FUNCTIONS[slot_i].positions
    position_params = slot_i === nothing ? String[] : Mojolearn._FUNCTIONS[slot_i].position_params
    cases, refusal = Any[], nothing
    if fskip === nothing
        for c in get(f, "cases", Any[])
            try
                push!(cases, function_case(c, positions, position_params))
            catch why
                SKIPPED_COUNT[] += 1  # (a case Julia cannot express: the template's LEFT line)
                @info "function case left" path get(c, "source", "") why = sprint(showerror, why)
            end
        end
        r = get(f, "refusal", nothing)
        if r !== nothing
            try
                refusal = (param = r["param"], value = case_value(r["kind"], get(r, "value", nothing)),
                           stage = get(r, "stage", ""), text = r["text"])
            catch
                SKIPPED_COUNT[] += 1
            end
        end
    end
    push!(FUNCTION_CASES, (path = path, skip = fskip, owes_case = get(f, "owes_case", false) === true,
                           twice = get(f, "twice", true) !== false, unknown_keyword = get(f, "unknown_keyword", nothing),
                           refusal = refusal, cases = cases))
end

LIGHT && @testset "the case file: every record read, the counts as its header states" begin
    for k in ("F", "E", "S", "V", "X", "M")
        println("cases $k $(length(_RECORDS[k]))")
        @test length(_RECORDS[k]) == get(_COUNTS, k, -1)
    end
    println("skipped $(SKIPPED_COUNT[])")
    @test length(CASES) + length(SKIPPED) == length(_RECORDS["E"])
end

const COLUMN = mojolearn_column()

# [mc_column_matches]: true / false, nothing for a word this runner does not know (the case fails, never skipped); the
# function cases' column words and the member cases' (test/member_cases.jl) alike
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

# ---- helpers

fixture(case) = FIXTURES[case.fixture]
# the fixture's x is row-major (rows x cols)
case_x(fx) = permutedims(reshape(fx.x, fx.cols, fx.rows))
slot(est, name) = Mojolearn._METHODS[findfirst(s -> s.estimator == est && s.name == name, Mojolearn._METHODS)]
has_input(est, bit) = (slot(est, "fit").inputs & bit) != 0
# A sequence fit sees one time step of the same features for each fixture row.
function case_input_x(case, fx = fixture(case))
    X = case_x(fx)
    return case.sequence_input ? reshape(X, fx.rows, 1, fx.cols) : X
end
# a fit with no X input at all (a label transformer, a forecaster's series, a fit on the constructor's arrays). An
# OPTIONAL X ("X:F32[n,d]?") sets NO_X beside X (IPWEstimator, the AFT fitters, the recurrent classifiers): its fit
# keeps the fixture's X, as the C runner's case_fit_of does (lane r8-jrlo, round 8: NO_X alone dropped X, and
# IPWEstimator refused "X is required when p is not given" in R's replay; Julia's had the same rule)
no_x_at_all(est) = has_input(est, Mojolearn._INPUT.no_x) && !has_input(est, Mojolearn._INPUT.X)

# a case's construct values with `extra` added (the extra value wins), as keywords
function params_of(case, extra::Pair{Symbol}...)
    params = Pair{Symbol,Any}[case.construct...]
    for (k, v) in extra
        filter!(p -> first(p) !== k, params)
        push!(params, k => v)
    end
    return params
end
model_of(est, params) = Estimator{Symbol(est)}(; params...)
# whether the core has the method (capi/mojolearn_core.h mojolearn_estimator_method: every output pointer may be NULL;
# an unknown method is refused in Python's AttributeError words)
core_has(est, name) = ccall(Mojolearn._fp_estimator_method[], Int64,
                            (Cstring, Cstring, Int64, Ptr{UInt8}, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64},
                             Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}),
                            est, name, 0, C_NULL, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL) == 0

# the y of a case's fit: the fixture's class numbers as numeric labels (the core encodes them) for a classifier, the
# fixture's targets for a regressor
function case_y(est, fx)
    has_input(est, Mojolearn._INPUT.y_codes) && return Int64.(fx.y_codes)
    has_input(est, Mojolearn._INPUT.y) && return fx.y
    return nothing
end
fit_case!(m, X, y; kw...) = y === nothing ? fit!(m, X; kw...) : fit!(m, X, y; kw...)

# THE CASE'S CONFORMANCE FIT (lane SFIX-CORE / W2-GEN feature 15, as capi/tests/capi_smoke.c `case_fit_call` runs it):
# every fit of the case first runs its X-less, keyword-free PARTIAL_FIT when the case names one (`before_fit`: the
# entry's `before_fit_method`, AutoARIMA's "search", called by its name; lane last-g2: was a scan of the estimator's
# methods for the PARTIAL_FIT op), and passes the case's fit keywords (`fit_keywords`: OrderedRMSE's permutation, NLME's
# AMT) before the test's own
case_keywords(case) = get(case, :fit_keywords, Pair{Symbol,Any}[])
function before_fit!(case, m)
    get(case, :before_fit, nothing) === nothing && return m
    i = findfirst(s -> s.estimator == case.estimator && s.name == case.before_fit, Mojolearn._METHODS)
    i === nothing && error("$(case.estimator): its case runs $(case.before_fit) first, which the package does not offer")
    Mojolearn._fit!(m, Mojolearn._METHODS[i], nothing, nothing, nothing, NamedTuple())
    return m
end
# THE POSITIONAL ARGUMENTS BY NAME (wave 10, box job cpc1-0089): a generated method's positional slots are Python's
# (econml's fit(Y, T, *, X): DRLearner's `fit!(model, y, T; X)`; IPWEstimator's `fit!(model, X, treatment, y, p)`),
# so the X and y given (`xg` / `yg`: given, `nothing` included) go where the method names them, every other positional
# slot before the last one given is left unset (`Mojolearn._UNSET`: not sent, as the method's own default), and an X
# the method takes by keyword only goes as the keyword `X` (the runtime's `_keyword_x`). `nothing` when the method
# names neither (a method of `args...`) or has no slot for a y given: the caller passes its arguments as given. The
# 12 conformance fits of the causal estimators passed (X, y) as (Y, T) or (X, treatment): "Y must be
# one-dimensional", "IPWEstimator.fit() missing 1 required positional argument: 'y'", "unexpected keyword 'y'".
# Wave 17: ONE rule for the replays (the member cases' runner calls it too, with every named value: HFConfig's
# getindex(model, key)): the inputs in the slots of their own names in the Julia method for `args` that places the most
# of them; an unplaced slot before the last placed one is its generated default (`nothing` for X / y, `_UNSET`
# otherwise: the wrapper drops it). Answers (the positional values, the names placed); an input no slot names is the
# caller's to pass by keyword. (Deleted: `by_name`, this file's copy for fits, and member_cases.jl's first-slot test.)
function slot_positions(f, args::Vector{Any}, inputs::Vector{Pair{Symbol,Any}})
    best, placed = Any[], Symbol[]
    isempty(inputs) && return best, placed
    for d in methods(f, Tuple{map(typeof, args)...,Vararg{Any}})  # driver-loop: over the function's methods (a few)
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

# whether the model's fit! takes X by keyword only: its methods name positional slots (y, T, ...) and none is X (a
# method of `args...` names none and is not keyword-only)
x_keyword_only(m) = (ds = methods(fit!, Tuple{typeof(m),Vararg{Any}});
                     !any(d -> :X in Base.method_argnames(d), ds) && any(d -> :y in Base.method_argnames(d), ds))

# a fit of the case's model with the case's before-fit and fit keywords (the test's keywords after them); `args` as the
# replay passes them (X then y for a fit with an X input, y alone for one without), placed by the method's names
function cfit!(case, m, args...; kw...)
    m = before_fit!(case, m)
    xin = has_input(case.estimator, Mojolearn._INPUT.X)
    if length(args) <= (xin ? 2 : 1)
        xg, yg = xin && length(args) >= 1, length(args) >= (xin ? 2 : 1)
        X = xg ? args[1] : nothing
        inputs = Pair{Symbol,Any}[]
        xg && push!(inputs, :X => X)
        yg && push!(inputs, :y => args[end])
        pos, placed = slot_positions(fit!, Any[m], inputs)
        # (a method that names neither, or no slot for a y given: the arguments as given, below)
        if !isempty(placed) && (!yg || :y in placed)
            xkw = (xg && X !== nothing && !(:X in placed)) ? Pair{Symbol,Any}[:X => X] : Pair{Symbol,Any}[]
            return fit!(m, pos...; xkw..., case_keywords(case)..., kw...)
        end
        # (wave 23, box job cpc1-0095: an X given with no y to a fit whose X is keyword-only, econml's fit(Y, T, *, X):
        # no slot is named X, so nothing was placed and X went positionally as Y: "SLearner: Y must be one-dimensional"
        # where Python says "_MetaLearner.fit() missing 1 required positional argument: 'Y'", SLearner / TLearner /
        # XLearner; X goes as the keyword the runtime's `_keyword_x` reads, as the placed branch above sends it)
        if xg && !yg && X !== nothing && x_keyword_only(m)
            return fit!(m; X = X, case_keywords(case)..., kw...)
        end
    end
    return fit!(m, args...; case_keywords(case)..., kw...)
end

# (w12-audit: a forecaster's series y ("y:F32[s,o]") goes as the fixture's Vector, as a user passes it: the core takes a
# rank-1 y as ONE series, 1 x n (core/member_state_ops.mojo `member_state_y_series`, MOJOLEARN_INPUT_Y_SERIES); wave
# 10's reshape here, which hid that the core read it as n series of one observation, is reverted)

# THE CASE'S FIT FORM (lane W1C-GEN `fit_cases`, as the C runner's case_fit_of reads it): "xy" the fixture's X and y;
# "y_only" a label-only transformer's labels alone; "label_counts" X one column of ones (each row's label count) and y
# the fixture's codes; a fit without X (a forecaster's series) takes y alone; lane W2-GEN: 3 ("y_column") no X and the
# fixture's float y, one value per row (KaplanMeierFitter: the slot's y_rows sends it n x 1); 4 ("y_pairs") the fixture's
# X and y as rows x 2 (class code, float y) (RandomSurvivalForest's (event, time))
# the labels of a "label_counts" fit (one label per row: its count column is ones) as the label sets Julia takes
label_sets(y) = Any[y[i:i] for i in eachindex(y)]
# the case's fit, answering the fitted MODEL (wave 23, box job cpc1-0095: a fit whose Python answer is not the estimator,
# statsmodels' STL.fit() and its DecomposeResult, answers that object in Julia too, and fitted_digest(case_fit!(...))
# was given a NamedTuple of observed / seasonal / trend / resid / weights)
case_fit!(case, m; kw...) = (case_fit_call!(case, m; kw...); m)
# whether the class offers fit! (wave 17: a class whose constructor takes the data and fits, WaveletPacket(data), offers
# none in Julia, as Python offers no fit: python_capi/tests/test_conformance.py _UNREPLAYED_RULES, the template's rule)
offers_fit(est) = !isempty(methods(fit!, Tuple{Estimator{Symbol(est)},Vararg{Any}}))
# the case's fitted model made with `params`: by its fit, or (wave 23, box job cpc1-0095: the digest testset called
# fit!(::WaveletPacket, X), a MethodError) by the constructor that takes the data, with the case's X
fitted_of(case, params) = offers_fit(case.estimator) ? case_fit!(case, model_of(case.estimator, params)) :
                          Estimator{Symbol(case.estimator)}(case_input_x(case); params...)
function case_fit_call!(case, m; kw...)
    fx = fixture(case)
    est = case.estimator
    y = case_y(est, fx)
    form = get(case, :fit_form, "xy")
    if form == 3 || form == "y_column"
        return cfit!(case, m, fx.y; kw...)
    elseif form == 4 || form == "y_pairs"
        return cfit!(case, m, case_input_x(case, fx), hcat(Float64.(fx.y_codes), fx.y); kw...)
    elseif form == "y_only" || no_x_at_all(est)
        # (wave 2: a fit that takes no data at all, ExponentialSmoothing's endog given at construction, has the
        # signature fit!(model; ...): no positional `nothing`)
        y === nothing && !has_input(est, Mojolearn._INPUT.y) && return cfit!(case, m; kw...)
        return cfit!(case, m, y; kw...)
    elseif form == "label_counts"
        # (wave 17, box job cpc1-0092: the C form, X each row's label count (ones) and y the labels back to back, is
        # Julia's label sets, one vector per sample, as python_capi/tests/test_conformance.py `python_inputs` cuts it
        # for MultiLabelBinarizer.fit(y); the C form given to fit!(model, X, y) reached the core as two samples, the
        # first a matrix: "sample 0's labels have rank 2", 3 failures and an error)
        return cfit!(case, m, label_sets(y); kw...)
    end
    return y === nothing ? cfit!(case, m, case_input_x(case, fx); kw...) : cfit!(case, m, case_input_x(case, fx), y; kw...)
end
# THE X OF A FITTED CASE'S CALLS (wave 23, box job cpc1-0095): the fit's X without the columns the case's fit keywords
# name as the fit's own by number (lifelines' start_col / stop_col / event_col / id_col: CoxTimeVaryingFitter's
# predict_log_partial_hazard refused the fit's table, "X must hold the 1 covariate columns of the fit, in the fit's order
# (no start, stop, event, id, weights or strata column)", as lifelines takes an array of the covariates); every other
# case's X as it is. Once per case.
function call_x(case, X)
    ndims(X) == 2 || return X
    own = Set(Int(v) + 1 for (k, v) in case_keywords(case)
              if endswith(String(k), "_col") && v isa Integer && 0 <= v < size(X, 2))
    isempty(own) && return X
    return X[:, [j for j in 1:size(X, 2) if !(j in own)]]
end
# an estimator whose kernels exist on a GPU column only (IVFIndex): on a CPU library its fit is refused (needs a GPU)
gpu_only_here(case) = get(case, :gpu_only, false) && COLUMN.device === :cpu

# the first offered call of a fitted model (a call-stage refusal is raised there); a method without X is given none
function first_call(m::Estimator{N}, X) where {N}
    for name in Mojolearn._methods(Estimator{N})
        s = slot(String(N), name)
        (s.op == Mojolearn._OP_PARTIAL_FIT || s.output == Mojolearn._OUTPUT.self ||
         s.output == Mojolearn._OUTPUT.scalar) && continue
        x = (s.inputs & Mojolearn._INPUT.no_x) != 0 ? nothing : X
        return Mojolearn._apply(m, s, x, nothing, nothing, NamedTuple())
    end
    error("$(N) offers no call")
end

# true when f() raises the core's refusal containing `text` (`exact`: equal to it, as the C runners compare)
function refuses(f, text; exact::Bool = false)
    try
        f()
    catch err
        if !(err isa MojolearnError)
            @error "not the core's refusal" expected = text got = sprint(showerror, err)
            return false
        end
        (exact ? err.text == text : occursin(text, err.text)) && return true
        @error "another refusal" expected = text got = err.text
        return false
    end
    @error "no refusal" expected = text
    return false
end

# ---- the conformance cases

LIGHT && @testset "the cases are of the package's schema" begin
    @test CONFORMANCE_SCHEMA_HASH == Mojolearn.SCHEMA_HASH
end

@testset "every estimator constructs with its defaults and refuses as the core does" begin
    for (unit, case) in enumerate(CASES)
        mine(unit) || continue  # (the parallel plan: this shard's cases)
        conf_at("E " * String(case.estimator))  # (the one comparable unit, above)
        fx = fixture(case)
        X = case_input_x(case, fx)
        est = case.estimator
        @test model_of(est, params_of(case)) isa Estimator
        if gpu_only_here(case)
            # constructed on the CPU library, its fit refused in the core's words; nothing after (the C runner's rule)
            @test refuses(() -> case_fit!(case, model_of(est, params_of(case))), "needs a GPU")
            continue
        end
        case.param === nothing && continue      # a served estimator with no generic refusal: its other cases replay
        params = params_of(case, Symbol(case.param) => case.value)
        if case.stage == "construct"
            @test refuses(() -> model_of(est, params), case.text)
        elseif case.stage == "call"
            m = case_fit!(case, model_of(est, params))
            @test refuses(() -> first_call(m, X), case.text)
        else
            @test refuses(() -> case_fit!(case, model_of(est, params)), case.text)
        end
    end
end

LIGHT && @testset "an estimator the C path does not serve is refused by name" begin
    for (est, why) in SKIPPED
        why in ("c_pending", "unrouted") || continue
        @test_throws MojolearnError Mojolearn._construct(Estimator{Symbol(est)}, NamedTuple(), ())
    end
end

@testset "an unknown fit keyword, numeric labels in the core, a target axis" begin
    for (unit, case) in enumerate(CASES)
        mine(unit) || continue  # (the parallel plan: this shard's cases)
        conf_at("E " * String(case.estimator))  # (the one comparable unit, above)
        fx = fixture(case)
        X = case_input_x(case, fx)
        est = case.estimator
        y = case_y(est, fx)
        gpu_only_here(case) && continue
        if !offers_fit(est)
            # (a class whose constructor takes the data offers no fit!: the C fit's unknown keyword has no Julia call to
            # go with; it was Julia's MethodError, not a refusal)
            @info "no fit! of this class: its constructor takes the data (the unknown fit keyword is not replayed)" est
            continue
        end
        @test refuses(() -> case_fit!(case, model_of(est, params_of(case)); bogus = true), case.unknown_keyword)
        (get(case, :fit_form, "xy") == "xy" && !no_x_at_all(est)) || continue
        if case.labels
            # numeric labels: the core encodes them, predicts them back in the fit's eltype and keeps classes_
            for labels in (Float64.(fx.y_codes) .* 10, Int32.(fx.y_codes) .* Int32(10))
                fitted = cfit!(case, model_of(est, params_of(case)), X, labels)
                @test fitted.classes_ == eltype(labels)[0, 10]
                # (audit r8-jrlo, as R's test-conformance.R: GaussianProcessClassifier's and ExtraTreesClassifier's
                # classes_ is the core's "list" container (schema; the old package's `classes_ : list`), read by the
                # one nested reader as a Vector{Any} of the labels; every other classifier's keeps the fit's eltype)
                @test fitted.classes_ isa Vector{Any} || eltype(fitted.classes_) == eltype(labels)
                p = predict(fitted, X)
                @test eltype(p) == eltype(labels)
                @test all(in((0, 10)), p)
                if "score" in Mojolearn._methods(typeof(fitted))
                    @test score(fitted, X, labels) ≈ count(p .== labels) / length(labels)
                end
            end
            # another numeric eltype is copied once into Int64 and encoded by the core (text labels: the next testset)
            fitted = cfit!(case, model_of(est, params_of(case)), X, Int8.(fx.y_codes))
            @test fitted.classes_ == Int64[0, 1]
        end
        if case.targets > 0
            # the fit takes two targets; one prediction column per target where the estimator has a predict
            # (`targets` is set from the fit's y alone, tools/ops/gen_member_schema.py admit_cases: UMAP's supervised
            # fit takes a target axis and UMAP has no predict, as in Python); a predict the core has and the generated
            # wrappers do not offer is a failure
            Y = hcat(fx.y, 2 .* fx.y)
            fitted = cfit!(case, model_of(est, params_of(case)), X, Y)
            if "predict" in Mojolearn._methods(typeof(fitted))
                @test size(predict(fitted, X)) == (fx.rows, 2)
            else
                @test !core_has(est, "predict")
            end
            if :intercept_ in propertynames(fitted)
                @test length(fitted.intercept_) == 2
            else
                @test refuses(() -> attribute(fitted, :intercept_),
                              "AttributeError: '$est' object has no attribute 'intercept_'")
            end
        end
    end
end

@testset "text labels: one packed buffer to the core, which sorts them; predict maps indices through classes_" begin
    labelled = 0
    for (unit, case) in enumerate(CASES)
        mine(unit) || continue  # (the parallel plan: this shard's cases)
        conf_at("E " * String(case.estimator))  # (the one comparable unit, above)
        (case.labels && !gpu_only_here(case) && get(case, :fit_form, "xy") == "xy") || continue
        labelled += 1
        fx = fixture(case)
        X = case_input_x(case, fx)
        est = case.estimator
        # strings in the order of the class numbers: the same fit as the numeric labels, label for label
        text = ["c$c" for c in fx.y_codes]
        fitted = cfit!(case, model_of(est, params_of(case)), X, text)
        @test fitted.classes_ == ["c0", "c1"]
        p = predict(fitted, X)
        @test p isa Vector{String} && length(p) == fx.rows
        numeric = predict(cfit!(case, model_of(est, params_of(case)), X, Int64.(fx.y_codes)), X)
        @test p == ["c$c" for c in numeric]
        if "score" in Mojolearn._methods(typeof(fitted))
            # score takes its y as text labels too
            @test score(fitted, X, text) ≈ count(p .== text) / length(text)
        end
        # save / restore carry classes_ as TEXT: the restored model predicts the same strings
        # (a refusal is recorded as this case's failure and the other cases still replay: round two's DARTClassifier
        # restore was refused by the core, whose import forgets the fitted shape its labels_restore reads)
        restored = try
            restore_state(save_state(fitted))
        catch err
            err isa MojolearnError || rethrow()
            @error "restore refused by the core" est err.text
            err
        end
        @test restored isa Estimator
        if restored isa Estimator
            @test restored.classes_ == ["c0", "c1"]
            @test predict(restored, X) == p
        end
        # the core sorts by code point (Python's str order), not the language: "c1" < "ç0" ('c' U+0063 < 'ç' U+00E7)
        accented = [c == 0 ? "ç0" : "c$c" for c in fx.y_codes]
        @test cfit!(case, model_of(est, params_of(case)), X, accented).classes_ == ["c1", "ç0"]
        # Symbols and Chars are text too; a NUL inside a label and a non-text label are refused in words
        @test predict(cfit!(case, model_of(est, params_of(case)), X, Symbol.(text)), X) == p
        @test_throws ArgumentError cfit!(case, model_of(est, params_of(case)), X, [c == 0 ? "a\0b" : "c" for c in fx.y_codes])
        # a missing label is None to the core, which refuses it in Python's words (np.unique over None and str); the
        # adapter checks nothing of its own (wave 2: was an ArgumentError here, 31 failures once the core decided)
        @test refuses(() -> cfit!(case, model_of(est, params_of(case)), X,
                                  Union{Missing,String}[c == 0 ? missing : "c" for c in fx.y_codes]),
                      "TypeError: '<' not supported between instances of 'NoneType' and 'str'"; exact = true)
        # digest_ of a fit on text labels is SERVED (capi/mojolearn_core.h THE LABELS RULE, lane M-DIGEST: classes_ is
        # hashed as its text): 64 hex digits, the same for the same fit (round two expected the old refusal)
        if case.digest && COLUMN.numeric_mode === :identical
            d = fitted_digest(fitted)
            @test occursin(r"^[0-9a-f]{64}$", d)
            @test fitted_digest(cfit!(case, model_of(est, params_of(case)), X, text)) == d
        end
    end
    labelled == 0 && @info "no classifier case at this schema: the text-label path is not replayed"
end

@testset "a missing y is refused by the core in Python's words; a y Python ignores is taken" begin
    y_optional = hasproperty(Mojolearn._INPUT, :y_optional) ? Mojolearn._INPUT.y_optional : 0
    # wave 2 (box job cpc1-0080, 36 failures): the words are the core's, Python's own: the function's qualified name
    # (`_DiscreteNB.fit()` for MultinomialNB, `ElasticNet.fit()` for Lasso, `_AFTFitter.fit()`) and the argument's
    # name (lifelines' 'durations', Harmony's 'batch'), never "$est.fit()" and 'y' rebuilt here; the test asks for
    # Python's TypeError of a missing positional argument of fit, whole
    missing_y = r"^TypeError: [A-Za-z_][A-Za-z0-9_]*\.fit\(\) missing 1 required positional argument: '[A-Za-z_][A-Za-z0-9_]*'$"
    for (unit, case) in enumerate(CASES)
        mine(unit) || continue  # (the parallel plan: this shard's cases)
        conf_at("E " * String(case.estimator))  # (the one comparable unit, above)
        est = case.estimator
        (has_input(est, Mojolearn._INPUT.y) && !has_input(est, y_optional)) || continue
        X = case_input_x(case)
        if no_x_at_all(est)
            # a fit of y alone (a label transformer, a forecaster): y given as `nothing` (Python's None: Julia's
            # signature takes y positionally, so leaving it out is Julia's MethodError, before the core)
            @test refuses(() -> cfit!(case, model_of(est, params_of(case)), nothing), missing_y)
            continue
        end
        if get(case, :fit_form, "xy") == "label_counts"
            # (wave 17: a label-set fit has no X; its missing y is no label set at all, fit!(model), as Python's
            # MultiLabelBinarizer().fit(); the C form's column of counts went to the core as a sample's labels)
            @test refuses(() -> cfit!(case, model_of(est, params_of(case))), missing_y)
            continue
        end
        @test refuses(() -> cfit!(case, model_of(est, params_of(case)), X), missing_y)
    end
    # KMeans.fit(X, y=None): Python ignores y; the wrapper takes it and sends none
    X = case_x(FIXTURES["shared"])
    @test fit!(KMeans(n_clusters = 2, random_state = 7), X, zeros(size(X, 1))) isa Estimator
end

@testset "query methods are sized by the core (the two-call protocol), never by a guessed width" begin
    asked = 0
    for (unit, case) in enumerate(CASES)
        mine(unit) || continue  # (the parallel plan: this shard's cases)
        conf_at("E " * String(case.estimator))  # (the one comparable unit, above)
        fx = fixture(case)
        X = case_input_x(case, fx)
        est = case.estimator
        slots = [slot(est, n) for n in Mojolearn._methods(Estimator{Symbol(est)})]
        queries = [s for s in slots if s.query >= 0 && s.output == Mojolearn._OUTPUT.rows]
        (isempty(queries) || gpu_only_here(case)) && continue
        # (wave 2: a fit the core refuses is this case's failure, named, and the other cases still replay; ARIMA's
        # refusal aborted the whole testset in box job cpc1-0080)
        m = try
            fitted_of(case, params_of(case))
        catch err
            err isa MojolearnError || rethrow()
            @error "the case's fit was refused" est err.text
            @test err === nothing
            continue
        end
        X = call_x(case, X)
        for s in queries
            asked += 1
            out = try
                Mojolearn._apply(m, s, X, nothing, nothing, NamedTuple())
            catch err
                err
            end
            # (wave 17: every assertion names the estimator and the query, so a failure says which: box job cpc1-0092's
            # 37 failures here named none; a refusal also prints its words)
            q = (est, s.name)
            if out isa MojolearnError
                # a query whose size the inputs do not give (kneighbors' k): refused by the core's sizing in words.
                # (wave 23, box job cpc1-0095, 11 failures read: a query is also refused, in Python's words, for an
                # argument this replay does not give (ARIMA.forecast's steps, GARCH.simulate's nobs, AutoARIMA's nsteps,
                # DiffusionMap.pseudotime's root: "X.name() missing 1 required positional argument") and for the case's
                # fitted settings (HDBSCAN without prediction_data, predict_classes of an RMSE fit, SVC without
                # probability: "has no attribute 'predict_log_proba'"): the core's refusal of THIS query, named in its
                # words; its sizing is not replayed by this case, said so. Any other refusal still fails, printed.)
                # (lane w24-audit: only the two refusals a query's schema can give it are accepted, each in its exact
                # form: a required argument of THIS query the replay does not give ("<Class>.<query>() missing N
                # required positional argument") and the fitted settings' AttributeError for THIS query ("has no
                # attribute '<query>'"); a refusal that merely mentions the query's name was accepted before and now fails)
                # (wave 27, box job cpc1-0097, 4 shards red: the fitted settings' refusal of THIS query is also the core's
                # ValueError whose subject is the query, "mojolearn <query>: ..." / "mojolearn: <query> ...": HDBSCAN's
                # membership_vector and all_points_membership_vectors without prediction_data (cuML's own refusal,
                # hdbscan.pyx:1104-1108) and predict_classes of an RMSE fit (the verified conformance cases
                # identity.api.<est>.predict_classes.refused). Anchored at the text's start and on the query as subject.)
                named = (out.kind === :TypeError &&
                         occursin(Regex("\\." * s.name * "\\(\\) missing \\d+ required positional argument"), out.text)) ||
                        (out.kind === :AttributeError && occursin("has no attribute '" * s.name * "'", out.text)) ||
                        (out.kind === :ValueError &&
                         occursin(Regex("^ValueError: mojolearn:? " * s.name * "[: ]"), out.text))
                named && @info "the case's call of this query is refused by the core: its sizing is not replayed here" q out.text
                @test (q, out.kind === :NotImplementedError || named ? "" : "$(out.kind): $(out.text)") == (q, "")
                continue
            end
            # (wave 23: a query's rows follow X's only when it takes X; one without X (get_precision's d x d, a
            # forecast's steps, sample's n_samples, get_level's series) is sized by the core from the fit and its
            # keywords: 21 failures compared those with the replay's rows)
            takes_x = (s.inputs & Mojolearn._INPUT.X) != 0
            takes_x || continue
            if s.rich !== nothing && Tuple(Symbol(o[1]) for o in s.rich.outputs) == (:distances, :indices)
                @test (q, keys(out)) == (q, (:distances, :indices))
                @test (q, size(out.distances)) == (q, size(out.indices))
                @test (q, size(out.indices, 1)) == (q, fx.rows)
            elseif s.shape === :k
                # a core-sized answer (column rule :k) has X's rows as its first axis, or as its last where the core
                # answers a row of the inputs per replicate (NonlinearMixedEffects.simulate: replicates x rows)
                outs = out isa NamedTuple ? values(out) : (out,)
                @test (q, map(o -> size(o, 1) == fx.rows || size(o, ndims(o)) == fx.rows ? fx.rows : size(o), outs)) ==
                      (q, map(_ -> fx.rows, outs))
            else
                # (a query of several outputs, predict_with_leaves' (prediction, leaves), is a NamedTuple: each output
                # one row per input row)
                @test (q, map(o -> size(o, 1), out isa NamedTuple ? values(out) : (out,))) ==
                      (q, map(_ -> fx.rows, out isa NamedTuple ? values(out) : (out,)))
            end
            # sized as its base method where its shape is the base's (predict_log_proba as predict_proba); both take X
            i = findfirst(t -> t.op == s.op && t.query < 0 && t.output == Mojolearn._OUTPUT.rows && t.shape === s.shape &&
                               (t.inputs & Mojolearn._INPUT.X) != 0, slots)
            if i !== nothing
                base = Mojolearn._apply(m, slots[i], X, nothing, nothing, NamedTuple())
                q = (est, s.name, slots[i].name)
                if out isa NamedTuple && base isa NamedTuple
                    @test (q, keys(out)) == (q, keys(base))
                    @test (q, map(size, out)) == (q, map(size, base))
                elseif out isa NamedTuple
                    # (wave 17: a query of several outputs over a base of one, predict's (mean, var) beside predict's
                    # mean: its first output, the prediction, is sized as the base; keys of a NamedTuple and of a
                    # Vector never agree, which failed 6 times)
                    @test (q, size(first(out))) == (q, size(base))
                else
                    @test (q, size(out)) == (q, size(base))
                end
            end
        end
    end
    asked == 0 && @info "no offered query method at this schema: the query sizing path is not replayed"
end

@testset "the column, device and numeric_mode by the library's rule, the fitted digest" begin
    @test COLUMN.device in (:cpu, :gpu)
    @test COLUMN.numeric_mode in (:identical, :fast)
    for (unit, case) in enumerate(CASES)
        mine(unit) || continue  # (the parallel plan: this shard's cases)
        conf_at("E " * String(case.estimator))  # (the one comparable unit, above)
        fx = fixture(case)
        X = case_input_x(case, fx)
        est = case.estimator
        y = case_y(est, fx)
        # ABI 10 (lane P3-F9): what a model runs on needs no fit and is the library's column
        fresh = model_of(est, params_of(case))
        @test numeric_mode_used(fresh) === COLUMN.numeric_mode
        @test vendor_used(fresh) === COLUMN.vendor
        gpu_only_here(case) && continue
        if case.digest && COLUMN.numeric_mode === :fast
            @test refuses(() -> fitted_digest(fitted_of(case, params_of(case))), "digest_ exists in identical mode only")
        elseif case.digest
            a = fitted_digest(fitted_of(case, params_of(case)))
            b = fitted_digest(fitted_of(case, params_of(case)))
            @test occursin(r"^[0-9a-f]{64}$", a)
            @test a == b
        end
        if case.device !== nothing
            key = Symbol(case.device.param)
            @test model_of(est, params_of(case, key => String(COLUMN.device))) isa Estimator
            other = COLUMN.device === :cpu ? "gpu" : "cpu"
            text = COLUMN.device === :cpu ? case.device.on_cpu : case.device.on_gpu
            bad = params_of(case, key => other)
            if COLUMN.device !== :cpu && case.device.on_gpu_served
                # device='cpu' on a GPU library is SERVED (core/column_forward.mojo: the CPU column's library beside
                # it answers): the model is made, and fitted where the device is read at the fit
                @test model_of(est, bad) isa Estimator
                case.device.stage != "construct" && @test fitted_of(case, bad).fitted
            elseif case.device.stage == "construct"
                @test refuses(() -> model_of(est, bad), text)
            else
                @test refuses(() -> fitted_of(case, bad), text)
            end
        end
        if case.mode !== nothing
            key = Symbol(case.mode.param)
            other = COLUMN.numeric_mode === :fast ? "identical" : "fast"
            params = params_of(case, key => other)
            if COLUMN.numeric_mode === :fast && case.mode.stage == "call"
                m = fitted_of(case, params)
                @test refuses(() -> first_call(m, X), case.mode.on_fast)
            elseif COLUMN.numeric_mode === :fast
                @test refuses(() -> fitted_of(case, params), case.mode.on_fast)
            else
                # an identical library answers `fast` with its identical kernels: the fit runs
                @test fitted_of(case, params) isa Estimator
            end
        end
    end
end

# ---- the runtime's own cases

const XS = case_x(FIXTURES["shared"])

LIGHT && @testset "handle release: close is idempotent, a closed model refuses, the collector frees" begin
    X = XS
    m = KMeans(n_clusters = 2, random_state = 7)
    @test m.handle != 0
    close(m)
    @test m.handle == 0
    close(m)                                    # twice: nothing to free
    err = try
        fit!(m, X)
        nothing
    catch e
        e
    end
    # (lane del-g2, core12: the core's closed words, mojolearn_estimator_closed_text)
    @test err isa MojolearnError && err.kind === :RuntimeError && err.text == "RuntimeError: this KMeans has been closed"
    for _ in 1:200
        fit!(KMeans(n_clusters = 2, random_state = 7), X)    # dropped at once: freed by their finalizers
    end
    GC.gc()
    GC.gc()
    @test true
    # a model of another process (a deserialized one) is refused in words, never sent to the core
    m = KMeans(n_clusters = 2)
    session = m.session
    m.session = UInt64(0)
    @test_throws MojolearnError fit!(m, X)
    m.session = session
    close(m)
    @test_throws ArgumentError deepcopy(KMeans(n_clusters = 2))
end

LIGHT && @testset "errors: the core's text and its class word" begin
    # (lane adopt-jl-lean, behind-c B8: the refusal's kind, message, field lines and "@problem" lines are the core's
    # parse, mojolearn_core_last_error_result, read by `_core_error`; the text constructor and its parse are deleted)
    e = MojolearnError(:ValueError, "ValueError: n_clusters=0 should be >= 1")
    @test e.kind === :ValueError
    @test sprint(showerror, e) == "ValueError: n_clusters=0 should be >= 1"
    @test isempty(e.fields) && isempty(e.problems)
    # B8b: a closed model's words come as a refusal the core classes
    k = KMeans(n_clusters = 2)
    close(k)
    closed = try
        predict(k, XS)
    catch err
        err
    end
    @test closed isa MojolearnError && closed.kind === :RuntimeError && occursin("closed", closed.text)
    @test_throws MojolearnError KMeans(n_clusters = 2, bogus_name = 1)   # the core's TypeError words
    err = try
        KMeans(n_clusters = 2, bogus_name = 1)
    catch e
        e
    end
    @test err.kind === :TypeError && occursin("bogus_name", err.text)
end

LIGHT && @testset "arrays: described as they are (ABI 14: never copied)" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    p = predict(m, X)
    # the core presents predict's output (mojolearn_member_output_form): a vector of int32 labels
    @test p isa Vector{Int32} && length(p) == size(X, 1)
    # (lane last-g2: every array is described, the dense pointer beside the describer is deleted; the core takes a
    # dense one by pointer from its descriptor)
    xarg(A) = Mojolearn._array_arg(A, "X")
    arg = xarg(X)
    @test !arg.copied && arg.dtype == Mojolearn._LAYOUT_STRIDED && arg.data.keep === X
    @test arg.data.words[15:16] == [8, 8 * size(X, 1)]              # column-major byte strides, as Julia holds it
    # row-major memory (the transpose of a Matrix): described as it is, its row-major strides
    rowmajor = PermutedDimsArray(permutedims(X), (2, 1))
    arg = xarg(rowmajor)
    @test !arg.copied && arg.data.words[15:16] == [8 * size(X, 2), 8]
    @test predict(m, rowmajor) == p
    # whole columns of a wider matrix: dense, described as they are
    cols = view(hcat(X, X), :, 1:3)
    @test !xarg(cols).copied
    @test predict(m, cols) == p
    # every other row of a taller matrix: strided with gaps, DESCRIBED (the core converts once)
    tall = zeros(2 * size(X, 1), size(X, 2))
    tall[1:2:end, :] = X
    gappy = view(tall, 1:2:size(tall, 1), :)
    d = xarg(gappy)
    @test d.dtype == Mojolearn._LAYOUT_STRIDED && !d.copied
    @test d.data.words[2] == Mojolearn._DTYPE_F64 && d.data.words[3] == 2
    @test d.data.words[7:8] == [size(X, 1), size(X, 2)] && d.data.words[15:16] == [16, 8 * size(tall, 1)]
    @test predict(m, gappy) == p
    # float32 and integer matrices: described in their own words (the core casts once); Float16 / Bool too
    @test predict(m, Float32.(X)) == p
    @test xarg(round.(Int64, 4 .* X)).data.words[2] == Mojolearn._DTYPE_I64
    @test xarg(Float16.(X)).data.words[2] == Mojolearn._DTYPE_F16
    @test xarg(X .> 0).data.words[2] == Mojolearn._DTYPE_BOOL      # (a BitMatrix laid out once as Bool bytes)
    @test xarg(X .> 0).copied                                       # (laid out here: never marked writable)
    # a vector X: described as rank 1, and the core refuses the rank in its words (row 1)
    @test xarg(X[:, 1]).data.words[3] == 1
    @test_throws MojolearnError predict(m, X[:, 1])
    # the training rows' output of fit_predict! is the fit's labels_
    labels = fit_predict!(KMeans(n_clusters = 2, random_state = 7), X)
    @test labels == m.labels_
    # a fit output is sized by the core (the two-call protocol with MOJOLEARN_SIZE_FIT_OUTPUT, ABI 10): the model itself,
    # first fit or refit (rows and width from this call's X, never from the last fit's)
    k = KMeans(n_clusters = 2, random_state = 7)
    @test size(fit_transform!(k, X)) == (size(X, 1), 2)
    handle = k.handle
    half = X[1:6, :]
    @test size(fit_transform!(k, half)) == (6, 2)              # a refit: the model's own state is asked
    @test k.handle == handle                                    # the model keeps its own state
    @test length(fit_predict!(k, half)) == 6
    if isdefined(Mojolearn, :StandardScaler)
        # the C smoke's refit case: a scaler fitted on 3 columns, refitted on 4: sized by THIS input (4), never the last
        # fit's 3 (a fitted state's own answer would be)
        sc = StandardScaler()
        @test size(fit_transform!(sc, X[:, 1:min(3, size(X, 2))])) == (size(X, 1), min(3, size(X, 2)))
        wide = hcat(X, X)
        @test size(fit_transform!(sc, wide)) == size(wide)
    end
    # a presented rank-2 output is a Matrix of the core's extents, a rank-1 a Vector (`_form_array`, layout only)
    A, code = Mojolearn._form_array(Int64[5, 2, Mojolearn._DTYPE_F32, 2, 5, 2, 0, 0])
    @test A isa Matrix{Float32} && size(A) == (5, 2) && (code & Mojolearn._LAYOUT_COLUMN_MAJOR) != 0
    v, _ = Mojolearn._form_array(Int64[5, 1, Mojolearn._DTYPE_I32, 1, 5, 0, 0, 0])
    @test v isa Vector{Int32} && length(v) == 5
end

LIGHT && @testset "attributes by name" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    @test size(m.cluster_centers_) == (2, size(X, 2))
    @test m.cluster_centers_ == attribute(m, :cluster_centers_)
    @test m.n_features_in_ == size(X, 2)
    @test m.n_iter_ isa Int64
    @test m.inertia_ isa Float64
    @test :cluster_centers_ in propertynames(m)
    @test_throws MojolearnError attribute(m, :no_such_attribute_)
end

LIGHT && @testset "parameters: set_params! before and after the fit, get_params" begin
    X = XS
    m = KMeans(n_clusters = 2, random_state = 7)
    @test get_params(m, :n_clusters) == 2
    set_params!(m; n_clusters = 3)
    @test get_params(m, :n_clusters) == 3
    fit!(m, X)
    @test size(m.cluster_centers_, 1) == 3
    @test get_params(m)[:n_clusters] == 3
    if isdefined(Mojolearn, :StandardScaler)
        # ABI 10: a FITTED model keeps its fit (scikit-learn's set_params; the C smoke's case): it still transforms, the
        # same rows as before when the new value is the one it had
        sc = fit!(StandardScaler(with_mean = false), X)
        before = transform(sc, X)
        set_params!(sc; with_std = true)
        @test get_params(sc, :with_std) == true
        @test transform(sc, X) == before
    end
    # ABI 10: a list / tuple / array value is answered by its elements (mojolearn_estimator_get_param_items), a list of
    # whole numbers exactly (INTEGERS), as it was given
    if isdefined(Mojolearn, :MinMaxScaler)
        @test get_params(MinMaxScaler(feature_range = (2, 3)), :feature_range) == (2.0, 3.0)
        exact = get_params(MinMaxScaler(feature_range = [2, 3]), :feature_range)
        @test exact == [2, 3] && eltype(exact) == Int64
    end
    # a parameter not given: the core's default (scikit-learn's KMeans n_clusters=8, capi/mojolearn_api.json)
    @test get_params(KMeans(), :n_clusters) == 8
    # `nothing` is Python's None, sent as None (KMeans' init takes no None: the core refuses it at fit, in its words,
    # the conformance case of capi/tests/conformance.cases); not passing init keeps "k-means++"
    @test get_params(KMeans(), :init) == "k-means++"
    @test refuses(() -> fit!(KMeans(n_clusters = 2, init = nothing), X), "got None")
    @test get_params(KMeans(init_centroids = nothing), :init_centroids) === nothing
end

LIGHT && @testset "the text buffer protocol: a short buffer is refused with the length, then the right length is read" begin
    m = KMeans(n_clusters = 2)
    kind, number, integer, handle = Ref{Int64}(-1), Ref{Float64}(0.0), Ref{Int64}(0), Ref{Int64}(0)
    len = Ref{Int64}(-1)
    short = zeros(UInt8, 4)
    # refused, nothing written, *text_length the text's bytes without the NUL
    @test Mojolearn._get_param(m.handle, "init", kind, number, integer, short, len, handle) != 0
    @test len[] == ncodeunits("k-means++")
    @test all(iszero, short)
    whole = zeros(UInt8, len[] + 1)
    @test Mojolearn._get_param(m.handle, "init", kind, number, integer, whole, len, handle) == 0
    @test kind[] == Mojolearn._VALUE.str
    @test String(whole[1:len[]]) == "k-means++" && whole[end] == 0x00
    # a value of another kind answers length 0; an unknown key leaves it unwritten and is refused in KeyError's words
    @test Mojolearn._get_param(m.handle, "n_clusters", kind, number, integer, short, len, handle) == 0 && len[] == 0
    len[] = -1
    @test Mojolearn._get_param(m.handle, "no_such_key", kind, number, integer, short, len, handle) != 0
    @test len[] == -1
    @test_throws MojolearnError get_params(m, :no_such_key)
    # the function output names use the same protocol (`_function_output`); every resolved function read its names
    # (wave 2, 14 failures: a function Python answers None for, set_numeric_mode's kind, has no output in the schema
    # and so no name to read; every name read is whole, and the protocol is exercised by the functions that have one)
    for f in Mojolearn._FUNCTIONS
        f.refused === nothing && @test all(!isempty, f.out_names)
    end
    @test any(f -> f.refused === nothing && !isempty(f.out_names), Mojolearn._FUNCTIONS)
end

LIGHT && @testset "save_state / restore_state" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    saved = save_state(m)
    @test saved isa SavedState
    r = restore_state(saved)
    @test predict(r, X) == predict(m, X)
    COLUMN.numeric_mode === :identical && @test fitted_digest(r) == fitted_digest(m)
end

LIGHT && @testset "nested estimators are state handles; the core clones them" begin
    if isempty(NESTED_PARAMS)
        @info "no offered estimator takes a nested estimator at this schema"
        @test_skip false
    end
    for (meta, param) in NESTED_PARAMS
        inner = LinearRegression()
        outer = try
            Estimator{Symbol(meta)}(; Symbol(param) => inner)
        catch err
            err
        end
        # the core judged the nested model in its words, or took it
        @test outer isa Estimator || (outer isa MojolearnError && outer.kind in (:TypeError, :ValueError))
        # the class of a model the core made (ABI 11: mojolearn_estimator_class names the state's class; W2-GEN), read
        # while it is open (wave 23, box job cpc1-0095: it was read after close(inner), whose handle is 0: "state is 0")
        outer isa Estimator && @test Mojolearn._state_class_name(inner.handle) === :LinearRegression
        close(inner)                            # cloned at construction: the outer model does not need it
        outer isa Estimator && @test outer.handle != 0
        outer isa Estimator || continue
        # scikit-learn's clone (ABI 10, mojolearn_estimator_clone): a new unfitted model of the outer one, although its
        # nested model was closed (the core cloned it at the construction)
        c = clone_model(outer)
        @test c isa typeof(outer) && c.handle != 0 && c.handle != outer.handle && !c.fitted
        @test c.params == outer.params
        close(c)
        # a restore's model (ABI 14: the core's state blob, mojolearn_state_load) although its nested model was closed
        twin = restore_state(save_state(outer))
        @test twin.handle != 0 && twin.handle != outer.handle
        close(twin)
    end
end

LIGHT && @testset "clone_model: an unfitted model with the same parameters" begin
    X = XS
    m = fit!(KMeans(n_clusters = 3, random_state = 7), X)
    c = clone_model(m)
    @test c isa KMeans && c.handle != m.handle && !c.fitted
    @test get_params(c, :n_clusters) == 3 && get_params(c, :random_state) == 7
    # unfitted in the core: its digest is refused in the member's words
    @test_throws MojolearnError fitted_digest(c)
    # the same fit gives the same model
    fit!(c, X)
    @test predict(c, X) == predict(m, X)
    COLUMN.numeric_mode === :identical && @test fitted_digest(c) == fitted_digest(m)
end

LIGHT && @testset "the training digest, the version" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    if COLUMN.numeric_mode === :identical
        t = training_digest(m)
        @test occursin(r"^[0-9a-f]{64}$", t)
        @test t != fitted_digest(m)                     # the training records, hashed apart from the fitted state
        @test training_digest(fit!(KMeans(n_clusters = 2, random_state = 7), X)) == t
    else
        @test_throws MojolearnError training_digest(m)
    end
    @test_throws MojolearnError training_digest(KMeans(n_clusters = 2))   # unfitted
    v = mojolearn_version()
    @test v isa String && !isempty(v)
end

LIGHT && @testset "model files: save_model / load_model / model_format (the Python package's files)" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    bytes = save_model(m)
    @test bytes isa Vector{UInt8} && !isempty(bytes)
    @test startswith(model_format(bytes), "mojolearn-kmeans")
    r = load_model(KMeans, bytes)
    @test r isa KMeans && r.fitted && r.handle != m.handle
    @test predict(r, X) == predict(m, X)
    COLUMN.numeric_mode === :identical && @test fitted_digest(r) == fitted_digest(m)
    # to a path and back
    path = tempname() * ".mojolearn"
    try
        @test save_model(path, m) == path
        @test model_format(path) == model_format(bytes)
        @test predict(load_model(KMeans, path), X) == predict(m, X)
    finally
        rm(path; force = true)
    end
    # a file of another class is refused in words (its state freed); bytes that are no model file, in the core's words
    @test_throws MojolearnError load_model(LinearRegression, bytes)
    @test_throws MojolearnError model_format(UInt8[0x6e, 0x6f, 0x74])
    @test_throws MojolearnError save_model(KMeans(n_clusters = 2))     # unfitted: the Python save's refusal
end

LIGHT && @testset "values: INTEGERS, TEXTS; arrays: rank 3, sparse; functions: text labels" begin
    v = Mojolearn._Named()
    Mojolearn._pack!(v, "classes", Int64[3, 2^60 + 1])
    Mojolearn._pack!(v, "names", ["a", "bc"])
    Mojolearn._pack!(v, "weights", [1.5, 2.5])
    @test v.kinds == [Mojolearn._VALUE.integers, Mojolearn._VALUE.texts, Mojolearn._VALUE.array]
    @test v.tuples[1] == Int64[3, 2^60 + 1] && v.integers[1] == 2       # exact, beyond 2^53
    @test v.texts[2] == UInt8['a', 0x00, 'b', 'c', 0x00] && v.integers[2] == 2
    @test_throws ArgumentError Mojolearn._pack!(Mojolearn._Named(), "names", ["a\0b"])
    # X of rank 3 (samples, steps, features): DESCRIBED as Julia holds it (ABI 14: no permuting copy), n rows of t * f
    A = reshape(Float32.(1:24), 2, 3, 4)                # n 2, t 3, f 4
    a = Mojolearn._described(A, "X")
    # (lane adapters-thin K7 row 22: `_Arr` has no steps; lane behind-c-b, E2: the form ask reads them from the
    # descriptor too, mojolearn_member_call_form: `_steps_word` deleted)
    @test a.rank == 3 && a.rows == 2 && a.cols == 12 && !a.copied && a.dtype == Mojolearn._LAYOUT_STRIDED
    @test a.data.words[3] == 3 && a.data.words[7:9] == [2, 3, 4] && a.data.words[15:17] == [4, 8, 24]
    P = PermutedDimsArray(permutedims(A, (3, 2, 1)), (3, 2, 1))
    b = Mojolearn._described(P, "X")
    @test b.data.words[7:9] == [2, 3, 4] && b.data.words[15:17] == [48, 16, 4]
    # a function's text labels: one TEXT array of rank 1
    data, rank, shape, dtype = Mojolearn._function_array(["x", "y", "x"], "y_true")
    @test rank == 1 && shape == [3] && dtype == Mojolearn._DTYPE_TEXT && count(iszero, data) == 3
    # (ABI 14: a grid goes to the core as ONE TREE value)
    t = Mojolearn._Named()
    Mojolearn._pack_tree!(t, "param_grid", Dict("a" => [1, 2]))
    @test t.kinds == [Mojolearn._VALUE_TREE] && t.integers == [5]           # dict, key, list, two ints
    @test t.handles[1][1] == Mojolearn._TREE_DICT | (1 << 8)
    # (lane adopt-jl-lean, core-forms B3: a grid candidate is the core's VALUES, read by the one nested reader; the
    # positions lookup `_grid_candidate` and the grid read-back `_grid_of` are deleted) THE KEY SEGMENTS decoded
    @test Mojolearn._key("12") === 12 && Mojolearn._key("%s12") == "12" && Mojolearn._key("%i-1") === -1
    @test Mojolearn._key("%r0%2E5") === 0.5 && Mojolearn._key("a%2Eb%25") == "a.b%" && Mojolearn._key("%N") === nothing
    @test Mojolearn._key("%T") === true && Mojolearn._key("%F") === false && Mojolearn._key("%s") == ""
    # a placed tree as Python's dicts (`dicts`), an empty mapping an empty Dict; a handle given mapped to the caller's model
    tree = Pair{String,Any}["a" => 2, "b" => Pair{String,Any}["%i-1" => "v"], "c" => Pair{String,Any}[]]
    @test Mojolearn._finish(tree, true) == Dict{String,Any}("a" => 2, "b" => Dict{Any,Any}(-1 => "v"),
                                                            "c" => Dict{String,Any}())
    @test Mojolearn._finish(Pair{String,Any}["x" => 1]) == (x = 1,)
    k = KMeans(n_clusters = 2)
    @test Mojolearn._given(Dict{String,Any}("est" => Mojolearn._Given(k.handle)),
                           Dict{Int64,Any}(k.handle => k), "probe")["est"] === k
    @test_throws MojolearnError Mojolearn._given(Mojolearn._Given(-7), Dict{Int64,Any}(), "probe")
    close(k)
end

using SparseArrays, LinearAlgebra

LIGHT && @testset "sparse X through the descriptor (SparseArrays extension)" begin
    S = sparse([1, 3, 2], [1, 1, 2], [1.0, 2.0, 3.0], 3, 2)
    s = Mojolearn._Method("Probe", "fit", :none)
    s.inputs = Mojolearn._INPUT.X | Mojolearn._INPUT.sparse
    a = Mojolearn._x_arg(S, s)  # (lane adapters-thin K7 row 22: `_x_arg` answers the argument alone, no step word)
    @test a.dtype == Mojolearn._LAYOUT_SPARSE && !a.copied && a.rows == 3 && a.cols == 2
    d = a.data.ref[]
    one_counted = Mojolearn._SPARSE_ONE_BASED | Mojolearn._SPARSE_COUNTED
    @test d.layout == Mojolearn._SPARSE_CSC && d.nnz == 3 && d.flags == one_counted
    @test d.data_dtype == Mojolearn._DTYPE_F64 && d.index_dtype == Mojolearn._DTYPE_I64
    # ABI 15 (MOJOLEARN_SPARSE_COUNTED): the lent arrays' element counts after the twelve words
    @test d.pointer_count == length(S.colptr) && d.index_count == length(S.rowval) && d.data_count == length(S.nzval)
    # the C struct mojolearn_sparse with its counts: fifteen 8-byte words in the header's field order (audit-a3-julia
    # F6: a field out of order is a wrong read in the core, not an error)
    @test sizeof(Mojolearn._Sparse) == 8 * 15
    @test [fieldoffset(Mojolearn._Sparse, i) for i in 1:15] == [8 * (i - 1) for i in 1:15]
    @test fieldnames(Mojolearn._Sparse) == (:layout, :rows, :cols, :nnz, :data, :data_dtype, :indices, :index_dtype,
                                            :pointers, :pointer_dtype, :flags, :reserved, :pointer_count,
                                            :index_count, :data_count)
    # passed where Julia holds them, never copied: values, row indices (CSC minor), column pointers (CSC major), from 1
    @test d.data == Ptr{Cvoid}(pointer(S.nzval)) && d.indices == Ptr{Cvoid}(pointer(S.rowval)) &&
          d.pointers == Ptr{Cvoid}(pointer(S.colptr)) && d.reserved == 0
    @test S.colptr[1] == 1 && d.pointer_dtype == Mojolearn._DTYPE_I64
    t = Mojolearn._x_arg(transpose(S), s)
    @test t.data.ref[].layout == Mojolearn._SPARSE_CSR && t.rows == 2 && t.cols == 3
    # the transpose's CSR arrays are S's own CSC arrays (no copy), its nnz S's
    td = t.data.ref[]
    @test td.pointers == d.pointers && td.indices == d.indices && td.nnz == 3 && td.flags == one_counted
    # Int32 indices are passed as they are; Float32 values too
    S32 = SparseArrays.SparseMatrixCSC{Float32,Int32}(S)
    a32 = Mojolearn._x_arg(S32, s)
    d32 = a32.data.ref[]
    @test d32.index_dtype == Mojolearn._DTYPE_I32 && d32.pointer_dtype == Mojolearn._DTYPE_I32 &&
          d32.data_dtype == Mojolearn._DTYPE_F32 && d32.pointers == Ptr{Cvoid}(pointer(S32.colptr))
    # a method that takes no sparse X (ABI 14, core-admission row 34): the descriptor with MOJOLEARN_SPARSE_DENSIFY, the
    # core makes it dense (never this runtime)
    s.inputs = Mojolearn._INPUT.X
    dense = Mojolearn._x_arg(S, s)
    @test dense.dtype == Mojolearn._LAYOUT_SPARSE && !dense.copied
    @test (dense.data.ref[].flags & Mojolearn._SPARSE_DENSIFY) != 0
    # (the densify rebuild keeps the counts and the flag)
    @test (dense.data.ref[].flags & Mojolearn._SPARSE_COUNTED) != 0 && dense.data.ref[].data_count == 3
end

LIGHT && @testset "methods without X, a y for transform, RESULT outputs, protocols, shaped attributes" begin
    X = XS
    offers(T, name) = isdefined(Mojolearn, T) && name in Mojolearn._methods(getfield(Mojolearn, T))
    if offers(:LabelEncoder, "transform")
        # a label transformer: fit and transform on y alone (TEXT y for TRANSFORM, ABI 10)
        le = fit!(LabelEncoder(), ["b", "a", "b"])
        @test le.classes_ == ["a", "b"]
        @test vec(transform(le, ["a", "b", "b"])) == [0, 1, 1]
        if offers(:LabelEncoder, "fit_transform")
            # a fit output of a fit without X: sized from y's rows (audit-a3-julia F1: X's 0 rows were asked)
            @test vec(fit_transform!(LabelEncoder(), ["b", "a", "b", "c"])) == [1, 0, 1, 2]
        end
    else
        @info "LabelEncoder.transform is not offered at this schema"
    end
    if offers(:KFold, "split")
        fresh = Mojolearn.ModelSelection.check_cv(cv = 2)
        @test Mojolearn.ModelSelection.check_cv(cv = fresh) === fresh
        # a splitter (no fit): Base.split extended for its type. The core answers its (train, test) pairs, one per split
        # (the core's container, decided 2026-12-09; lane r8-jrlo: was the flat train / train_ends / test / test_ends
        # fields read by name, which the core no longer answers), positions from 1: every row is tested once
        folds = split(KFold(n_splits = 3), X)
        @test length(folds) == 3 && all(f -> length(f) == 2, folds)
        @test sort(vcat((collect(f[2]) for f in folds)...)) == collect(1:size(X, 1))
    else
        @info "KFold.split is not offered at this schema"
    end
    if offers(:PCA, "get_feature_names_out")
        # get_feature_names_out: a TEXT field "names" of a RESULT
        p = fit!(PCA(n_components = 2), X)
        names = get_feature_names_out(p)
        @test names isa Vector{String} && length(names) == 2
    end
    if offers(:ParameterGrid, "__len__")
        # Python's __len__ / __getitem__ / __iter__ as Base.length / getindex / iterate; candidates as the caller's values
        g = ParameterGrid(param_grid = Dict("a" => [1, 2], "b" => [0.5]))
        @test length(g) == 2
        all_candidates = collect(g)
        @test length(all_candidates) == 2 && all(c -> c["b"] == 0.5, all_candidates)
        @test sort([c["a"] for c in all_candidates]) == [1, 2]
        @test g[1] == all_candidates[1] && g[end] == all_candidates[end]
    end
    if isdefined(Mojolearn, :GaussianMixture)
        # an attribute whose rank a setting decides (ABI 10, mojolearn_estimator_attribute_shape)
        k, d = 2, size(X, 2)
        full = fit!(GaussianMixture(n_components = k, covariance_type = "full", random_state = 0), X)
        @test size(full.covariances_) == (k, d, d)
        diag = fit!(GaussianMixture(n_components = k, covariance_type = "diag", random_state = 0), X)
        @test size(diag.covariances_) == (k, d)
    end
    if offers(:GaussianNB, "partial_fit")
        # partial_fit on labels: the first call's `classes` keyword (INTEGERS), later calls code y against them
        y = Int64.(FIXTURES["shared"].y_codes)
        nb = partial_fit!(GaussianNB(), X[1:6, :], y[1:6]; classes = [0, 1])
        partial_fit!(nb, X[7:end, :], y[7:end])
        @test nb.classes_ == [0, 1]
        @test length(predict(nb, X)) == size(X, 1)
    end
end

# ---- the public functions' conformance (capi/tests/conformance.cases X records, cases inline)

function_slot(path) = (i = findfirst(f -> f.path == path, Mojolearn._FUNCTIONS); i === nothing ? nothing :
                       Mojolearn._FUNCTIONS[i])
# an output of a call by name: the one output itself, or the NamedTuple's field; lane W2-GEN (feature 15): an
# expectation may name an ARRAY LIST's per-item RESULT field "<list>_<output>_<i>" (the C runner reads fields by name),
# which is item i + 1 of that output's Vector here
#   (wave 2, the reader rules of the C, Go, Rust, C++ and Lean runners) the call's outputs as a NamedTuple by name (one
# output wrapped by its name, unless the answer holds it beside the RESULT's fields of their own names: lowbit's w / b);
# a field by its own name; a DOTTED name ("distances.indptr", "train.0", "coeffs.0") walked from the output its first
# segment names: a key of a Dict or NamedTuple, an index of a list (from 0)
function output_named(f, got, name)
    one = Symbol(f.out_names[1])
    nt = got isa NamedTuple && (length(f.out_names) != 1 || hasproperty(got, one)) ? got : NamedTuple{(one,)}((got,))
    hasproperty(nt, Symbol(name)) && return getproperty(nt, Symbol(name))
    for o in f.out_names, l in f.lists
        m = match(Regex("^" * l * "_" * o * "_([0-9]+)\$"), name)
        m === nothing && continue
        return getproperty(nt, Symbol(o))[parse(Int, m.captures[1]) + 1]
    end
    parts = split(name, '.')
    if length(parts) > 1 && hasproperty(nt, Symbol(parts[1]))
        v = getproperty(nt, Symbol(parts[1]))
        for p in parts[2:end]  # (the name's segments: a handful)
            if v isa AbstractDict && haskey(v, String(p))
                v = v[String(p)]
            elseif v isa NamedTuple && hasproperty(v, Symbol(p))
                v = getproperty(v, Symbol(p))
            elseif (v isa AbstractVector || v isa Tuple) && all(isdigit, p) && parse(Int, p) < length(v)
                v = v[parse(Int, p) + 1]
            else
                error("no output named $name (no part $p)")
            end
        end
        return v
    end
    error("no output named $name")
end
# an output's elements in the core's row-major order, as float64 (what the C runner reads through mojolearn_result_get;
# a complex element is its (re, im) parts, as the C runner's float64 read of a C64 / C128 field)
function rowmajor(x)
    x isa Complex && return Float64[real(x), imag(x)]
    x isa Number && return Float64[x]
    # (wave 5: a nested output's item may be a tuple of numbers, butina_clustering's members.0, a MethodError in vec)
    x isa Tuple && (x = collect(x))
    # every rank by one rule: the axes reversed, then Julia's own order (julia.log: a RESULT field of rank > 2 is a
    # plain column-major Array, `_read_field`, which vec read column-major: 43 rank-3 mismatches; a PermutedDimsArray
    # over the core's row-major memory gives that memory back)
    flat = vec(permutedims(x, ndims(x):-1:1))
    eltype(flat) <: Complex && return Float64[p for z in flat for p in (real(z), imag(z))]
    return Float64.(flat)
end
# an expectation's dtype name as the Julia eltype the runtime answers it in
const EXPECT_TYPES = Dict("F32" => Float32, "F64" => Float64, "I32" => Int32, "I64" => Int64, "U8" => UInt8,
                          "U32" => UInt32, "I8" => Int8, "C64" => ComplexF32, "C128" => ComplexF64, "TEXT" => String,
                          "DATETIME_NS" => Int64,  # (a datetime output is its Int64 ticks in the input's unit)
                          # lane r8-cpp-rust: a BOOL output is a Bool array, a BF16 output its raw UInt16 bits
                          # (runtime.jl _io_type)
                          "BOOL" => Bool, "BF16" => UInt16,
                          "F16" => Float16)  # (runtime.jl: a float16 answer is a Float16 array)
same_bits(a::Float64, b::Float64) = reinterpret(UInt64, a) == reinterpret(UInt64, b)

# lane adapt2: one light case per second-wave form
LIGHT && @testset "the second wave's forms: tuple texts, lent, digest, held arrays, class constant" begin
    # (lane thin8-g2: a list of tuples is ONE TREE value; tuple_texts is deleted)
    t = Mojolearn._Named()
    Mojolearn._pack!(t, "named", [("w", 1), ("b", 2)])
    @test t.kinds[1] & 255 == Mojolearn._VALUE_TREE
    v = Mojolearn._Named()
    Mojolearn._pack!(v, "a", [1.0, 2.0])
    Mojolearn._pack!(v, "b", [1.0, 2.0])
    # (lane adapters-thin K7 row 9: every construction ARRAY is lent, whatever its size; the core decides)
    lent = Mojolearn._lend!(v)
    @test haskey(lent, "a") && haskey(lent, "b")
    # lane adapters-thin K5: digest(value) is ONE TREE with the leaf kinds, its arrays the items list
    t, items = Mojolearn._Named(), Any[]
    Mojolearn._pack_tree!(t, "value", Any[nothing, true, 3, "ab", UInt8[0x00, 0x01], 1.0, Dict("k" => Int32[1, 2]),
                                       DigestRecord("C", ["n" => 1]), Bool[1, 0]]; arrays = items, leaves = true)
    kinds = [w & 255 for w in t.handles[end][1:2:end]]
    @test kinds == [Mojolearn._TREE_LIST, Mojolearn._VALUE.None, Mojolearn._VALUE.bool, Mojolearn._VALUE.int,
                    Mojolearn._VALUE.str, Mojolearn._TREE_BYTES, Mojolearn._VALUE.float, Mojolearn._TREE_DICT,
                    Mojolearn._VALUE.str, Mojolearn._TREE_ARRAY, Mojolearn._TREE_RECORD, Mojolearn._VALUE.str,
                    Mojolearn._VALUE.int, Mojolearn._TREE_ARRAY]
    @test length(items) == 2 && items[2] isa Vector{Bool}
    # (a TEXT leaf carries its UTF-8 byte length + 1 in word 2: "ab" is node 4; a text holding NUL packs whole)
    @test t.handles[end][10] == 3
    u = Mojolearn._Named()
    Mojolearn._pack_tree!(u, "value", "a\0é"; leaves = true)
    @test u.handles[end][2] == 5 && u.texts[end] == UInt8[0x61, 0x00, 0xc3, 0xa9, 0x00]
    record = Mojolearn.DigestRecord("Layer", Pair{String,Any}["field" => ("a\0b",)])
    Mojolearn._pack_tree!(u, "value", record; leaves = true)
    # Record, field name, tuple, text leaf, with one terminator per node in that order.
    @test u.texts[end] == collect(codeunits("Layer\0field\0\0a\0b\0"))
    p = Float32[0.5, -1.0, 0.25]
    g = Float32[0.25, 0.5, -0.5]
    opt = SGD([p]; lr = 0.5)
    step(opt, [g])
    @test p == Float32[0.375, -1.25, 0.5]
    @test opt.momentum == 0.0
    @test_throws ArgumentError step(opt, [view(g, 1:2:3)])
    @test p == Float32[0.375, -1.25, 0.5]
    @test ConstantLR(peak_lr = 0.1).kind == "constant"
end

@testset "the public functions' conformance cases (inline: values, arrays, expectations)" begin
    isempty(FUNCTION_CASES) && @info "no public function at this schema: nothing to replay"
    # parity-api audit (2026-12-09): replayed at the repository root (this file is three levels below it): a case text
    # naming a repository file or output directory ("src/..." or "build/...": lm_corpus.prepare's corpus, rank file and
    # cache in capi/tests/conformance.cases) is relative to the root, and Pkg.test runs elsewhere
    cd(normpath(joinpath(@__DIR__, "..", "..", ".."))) do
    for (unit, entry) in enumerate(FUNCTION_CASES)
        mine(unit) || continue  # (the parallel plan: this shard's functions)
        if entry.skip !== nothing
            @info "function not replayed" entry.path entry.skip
            continue
        end
        f = function_slot(entry.path)
        if f === nothing
            # not offered in Julia: functions_generated.jl's NOT OFFERED list says why
            @info "function not offered in Julia" entry.path
            continue
        end
        if isempty(entry.cases)
            # owes_case: the function has no inline case yet (a property check only in the C runner)
            @info "function owes its first inline case" entry.path
            @test_broken !entry.owes_case
            continue
        end
        conf_at("F " * String(entry.path))  # (the one comparable unit, above)
        for c in entry.cases
            # (wave 2, box job cpc1-0080: an error outside a @test, neighbors_graph's 'no output named distances.indptr',
            # ended the whole testset and no later function was replayed: each case's error is that case's failure)
            # (wave 2, as the C, Go, Rust, C++ and Lean runners' case_skip) a case of another column is not replayed (a
            # fast library's set_numeric_mode case on an identical one); a column word this runner does not know fails
            here = mc_column(c.column)
            if here === nothing
                @error "a column word this runner does not know" entry.path c.column
                @test here !== nothing
                continue
            end
            here || continue
            try
            run_case = () -> Mojolearn._function_call(f, (; c.arrays...), (; c.values...), ())
            if c.refusal !== nothing
                @test refuses(run_case, c.refusal; exact = true)
                continue
            end
            got = run_case()
            # a process-state function (the entry's twice false) is called once: a second call answers differently
            # by definition and changes the process for later cases
            twice = !hasproperty(entry, :twice) || entry.twice
            again = twice ? run_case() : nothing
            for x in c.expect
                out = output_named(f, got, x.name)
                # lane W2-GEN (feature 15): the expected dtype (arrays only: a scalar output is a Float64, as the C
                # runner skips its dtype), the expected shape (Python's order), the exact TEXT (the field's first value)
                if hasproperty(x, :dtype) && out isa AbstractArray && haskey(EXPECT_TYPES, x.dtype)
                    @test eltype(out) == EXPECT_TYPES[x.dtype]
                end
                hasproperty(x, :shape) && out isa AbstractArray && @test collect(size(out)) == x.shape
                if hasproperty(x, :text)
                    @test (out isa AbstractString ? out : first(out)) == x.text
                    continue
                end
                if hasproperty(x, :contains)
                    # lane mrun2-g2 (cases2: function_smoke.c's econtains): the TEXT output (its values one per line,
                    # as the C runner reads the NULs between them) holds the substring
                    text = out isa AbstractString ? out : out isa AbstractArray ? join(String.(out), '\n') : nothing
                    good = text !== nothing && occursin(x.contains, text)
                    good || @error "function output lacks the text" entry.path x.name x.contains c.source
                    @test good
                    continue
                end
                a = rowmajor(out)
                @test length(a) == length(x.values)
                # (wave 17, julia.log resample x5: a DATETIME_NS case array reaches the core as Julia's DateTime, in
                # milliseconds (`case_array`: Julia has no finer DateTime), and the core keeps an input's unit, so a
                # datetime output is in milliseconds: the case's nanoseconds are expected as milliseconds, the same
                # conversion as the input's; got 1.5778368e12 for want 1.5778368e18 compared ms to ns)
                scale = hasproperty(x, :dtype) && x.dtype == "DATETIME_NS" ? 1.0e6 : 1.0
                for i in 1:min(length(a), length(x.values))
                    want = x.values[i] / scale
                    # a NaN is expected as a NaN (its payload is the platform's, not the case's literal)
                    good = isnan(want) ? isnan(a[i]) : x.tolerance == 0 ? same_bits(a[i], want) :
                           isinf(want) ? a[i] == want : abs(a[i] - want) <= x.tolerance
                    good || @error "function output differs" entry.path x.name i got = a[i] want c.source
                    @test good
                end
                # the same call twice gives the same bits
                if twice
                    b = rowmajor(output_named(f, again, x.name))
                    @test length(b) == length(a) && all(same_bits.(a, b))
                end
            end
            catch err
                @error "function case failed" entry.path c.source exception = (err, catch_backtrace())
                @test err === nothing
            end
        end
        # with the first succeeding case's arrays: the unknown keyword in Python's words, and the schema's refusal
        k = findfirst(c -> c.refusal === nothing, entry.cases)
        if k === nothing
            @info "every inline case of this function is a refusal: the unknown keyword has no arrays to go with" entry.path
            continue
        end
        ok = entry.cases[k]
        run_with = (values, extra) -> Mojolearn._function_call(f, (; ok.arrays...), (; values...), extra)
        @test refuses(() -> run_with(ok.values, (bogus = true,)), entry.unknown_keyword; exact = true)
        r = entry.refusal
        if r !== nothing
            bad = Pair{Symbol,Any}[p for p in ok.values if first(p) !== Symbol(r.param)]
            push!(bad, Symbol(r.param) => r.value)
            @test refuses(() -> run_with(bad, ()), r.text)
        end
    end
    end  # cd
end

# ---- the member cases (record kind M, lane mrun-g2: test/member_cases.jl; the reference capi/tests/member_cases_run.h)
include("member_cases.jl")

@testset "member cases (M records): make, call, read, compare through the public API" begin
    replayed, other = 0, 0
    skipped = String[]
    # replayed at the repository root, as the C runner (a case's {case_dir} and repository paths are relative to it)
    cd(normpath(joinpath(@__DIR__, "..", "..", ".."))) do
        for (unit, r) in enumerate(_RECORDS["M"])
            mine(unit) || continue  # (the parallel plan: this shard's records)
            if !(r isa AbstractDict)
                @error "member cases: an M record is not an object" r
                @test false
                continue
            end
            c, how = mc_run_case(r)
            if how === :column
                other += 1
            elseif how === :replayed
                replayed += 1
                conf_at("M $(c.lane).$(c.name)")  # (the one comparable unit, above; closed by the next case)
                isempty(c.fails) || push!(CONF_BAD, "M $(c.lane).$(c.name)")
                foreach(msg -> @error(msg), c.fails)
                @test isempty(c.fails)
            else
                # SKIPPED with the case's name and the reason: counted as broken, never as passed
                push!(skipped, "member case $(c.lane).$(c.name): $how")
                @test_skip "member case $(c.lane).$(c.name)" == ""
            end
        end
    end
    println("member cases: $replayed replayed, $other of another column, $(length(skipped)) skipped")
    foreach(s -> println("  SKIPPED ", s), skipped)
end

LIGHT && @testset "explicit folds: (train, test) pairs travel as ONE TREE, rows as given, unmarked" begin
    # lane adapters-thin K7 rows 7, 8: the core recognises explicit folds in a TREE (no folds detection or words here)
    # and shifts their rows once by the call's base (lane core12; lane del-g2 deleted the MOJOLEARN_VALUE_BASE1 mark
    # and `_VALUE_BASE1` itself, as R's test-folds.R: audit r8-jrlo, this testset never ran and named the deleted const)
    v = Mojolearn._Named()
    folds = [([1, 2, 3], [4]), ([2, 3, 4], [1])]
    Mojolearn._pack!(v, "cv", folds)
    @test v.kinds[end] == Mojolearn._VALUE_TREE
    words = v.handles[end]
    # LIST of 2, a TUPLE of 2, a LIST of 3 INT nodes, a LIST of 1, ...: rows as given (no shift here: the core's)
    @test words[1] == Mojolearn._TREE_LIST | (2 << 8) && words[3] == Mojolearn._TREE_TUPLE | (2 << 8)
    @test words[5] == Mojolearn._TREE_LIST | (3 << 8) && words[8] == 1 && words[12] == 3
    @test v.integers[end] == 15
end

LIGHT && @testset "a described float32 array of a construction is lent and pinned with its descriptor" begin
    v = Mojolearn._Named()
    x = rand(Float32, 8)
    Mojolearn._push_described!(v, "state", Mojolearn._VALUE.array, x)
    held = Mojolearn._lend!(v)
    if Mojolearn._VALUE_LENT != 0
        @test (v.kinds[end] & Mojolearn._VALUE_LENT) != 0
        @test held["state"] isa Mojolearn._Desc
        @test held["state"].keep === x                           # the caller's own array, pinned (no copy)
    end
end

# lane forms-c (ABI 15, capi/mojolearn_core.h "A TABLE X"): a table X is laid out as the header says. Read back from
# the built descriptor in Julia (no core call, no library): the table words, each piece's 12 words, the CELLS tags,
# words, offsets and bytes, and a CODES piece's flags and category piece. A stand-in categorical column (its own type
# answering `_codes_of`, as the CategoricalArrays extension does) gives refs from 1 with 0 missing.
struct _TableTestCat <: AbstractVector{String}
    refs::Vector{UInt32}
    levels::Vector{String}
end
Base.size(c::_TableTestCat) = size(c.refs)
Base.getindex(c::_TableTestCat, i::Int) = c.levels[c.refs[i]]
Mojolearn._codes_of(c::_TableTestCat) = (c.refs, c.levels)

LIGHT && @testset "the table X: numbers by descriptor, text as CELLS, categoricals as CODES from 1 (lane forms-c)" begin
    # (an address as the descriptor holds it: an Int64 word, or the runtime's Ptr)
    addr(p) = p isa Ptr ? UInt(p) : reinterpret(UInt64, Int64(p))
    words(p, n::Integer) = unsafe_wrap(Array, Ptr{Int64}(addr(p)), n)
    bytes(p, n::Integer) = unsafe_wrap(Array, Ptr{UInt8}(addr(p)), n)
    age = [31.0, 45.0, 27.0]
    city = Union{Missing,String}["Oslo", missing, "Kraków"]
    cat = _TableTestCat(UInt32[2, 0, 1], ["blue", "red"])
    X = (age = age, city = city, color = cat)
    s = Mojolearn._Method("Probe", "fit", :none)
    a = Mojolearn._x_arg(X, s)
    @test a.dtype == Mojolearn._X_TABLE && a.rows == 3 && a.cols == 3 && !a.copied
    h = a.data
    @test h isa Mojolearn._TableHold
    GC.@preserve h begin
        t = words(Mojolearn._ptr(a), Mojolearn._TABLE_WORDS)
        @test t[1] == 3 && t[2] == 3 && t[3] == 3 && t[5] == 0 && t[6] == 0
        pieces = words(t[4], 3 * Mojolearn._COLUMN_WORDS)
        piece(j) = pieces[(j - 1) * Mojolearn._COLUMN_WORDS + 1:j * Mojolearn._COLUMN_WORDS]
        # column 1: NUMBERS, its rank-1 strided descriptor pointing at the caller's own vector (no copy)
        p1 = piece(1)
        @test p1[1] == Mojolearn._COLUMN_NUMBERS && p1[2] == 0 && p1[3] == 3 && p1[4] == 0 && p1[11] == 0
        d1 = words(p1[5], Mojolearn._STRIDED_WORDS)
        @test d1[1] == Int64(UInt(pointer(age))) && d1[2] == Mojolearn._DTYPE_F64 && d1[3] == 1 && d1[7] == 3 &&
              d1[15] == 8
        # column 2: CELLS, a tag and a word per row, the UTF-8 bytes back to back, rows + 1 offsets; missing is NA
        p2 = piece(2)
        @test p2[1] == Mojolearn._COLUMN_CELLS && p2[2] == 1 && p2[3] == 3 && p2[4] == 0
        @test bytes(p2[5], 3) == UInt8[Mojolearn._CELL_TEXT, Mojolearn._CELL_NA, Mojolearn._CELL_TEXT]
        @test words(p2[6], 3) == Int64[0, 0, 0]
        offs = words(p2[8], 4)
        @test offs == Int64[0, 4, 4, 4 + ncodeunits("Kraków")]
        @test String(copy(bytes(p2[7], offs[4]))) == "OsloKraków"
        # column 3: CODES, the refs by their descriptor (UInt32, from 1: MOJOLEARN_COLUMN_ONE_BASED, 0 missing, not
        # shifted), its one category piece (CELLS of the levels) at aux
        p3 = piece(3)
        @test p3[1] == Mojolearn._COLUMN_CODES && p3[2] == 2 && p3[3] == 3 &&
              p3[4] == Mojolearn._COLUMN_ONE_BASED && p3[11] == 1
        d3 = words(p3[5], Mojolearn._STRIDED_WORDS)
        @test d3[1] == Int64(UInt(pointer(cat.refs))) && d3[2] == Mojolearn._DTYPE_U32 && d3[3] == 1 && d3[7] == 3
        c = words(p3[6], Mojolearn._COLUMN_WORDS)
        @test c[1] == Mojolearn._COLUMN_CELLS && c[2] == 2 && c[3] == 2
        @test bytes(c[5], 2) == UInt8[Mojolearn._CELL_TEXT, Mojolearn._CELL_TEXT]
        coffs = words(c[8], 3)
        @test coffs == Int64[0, 4, 7] && String(copy(bytes(c[7], 7))) == "bluered"
    end
    # cells of other kinds: an integer's value, a float's Float64 bits, nothing NONE, a wide unsigned, any other OTHER
    mixed = Any[7, 2.5f0, nothing, typemax(UInt64), true, 1 // 2]
    b = Mojolearn._x_arg((m = mixed,), s)
    hb = b.data
    GC.@preserve hb begin
        pm = words(words(Mojolearn._ptr(b), Mojolearn._TABLE_WORDS)[4], Mojolearn._COLUMN_WORDS)
        @test bytes(pm[5], 6) == UInt8[Mojolearn._CELL_INTEGER, Mojolearn._CELL_REAL, Mojolearn._CELL_NONE,
                                       Mojolearn._CELL_WIDE, Mojolearn._CELL_INTEGER, Mojolearn._CELL_OTHER]
        w = words(pm[6], 6)
        @test w[1] == 7 && reinterpret(Float64, w[2]) == 2.5 && reinterpret(Float64, w[4]) == Float64(typemax(UInt64))
        @test w[5] == 1 && words(pm[8], 7) == zeros(Int64, 7)
    end
    # a matrix X never reaches the table code (lane del-g2: a method that takes no table refuses one in the core's
    # words, core12 `_x_table_refuse`; the adapter's refusal is deleted)
    m =Mojolearn._x_arg(rand(Float32, 3, 2), s)
    @test m.dtype != Mojolearn._X_TABLE
    # a fit's eval_set X through the array block: rank 2, rows x cols, MOJOLEARN_X_TABLE
    # (wave 17: `_rich_array(a, key)`, its dtypes argument gone from the runtime; the call kept the old three)
    data, rank, shape, dtype = Mojolearn._rich_array(X, "eval_set")
    @test data isa Mojolearn._TableHold && rank == 2 && shape == Int64[3, 3] && dtype == Mojolearn._X_TABLE
end

# lane forms-c item 2 (ABI 15): every notice category the header names has its Python class (1 .. 8)
LIGHT && @testset "notice categories 1 .. 8 (DataConversionWarning, DeprecationWarning, ComplexWarning, NumericProfileSpeedWarning, FitFailedWarning)" begin
    @test Mojolearn._NOTICE_CATEGORIES == (:UserWarning, :RuntimeWarning, :UndefinedMetricWarning,
                                           :DataConversionWarning, :DeprecationWarning, :ComplexWarning,
                                           :NumericProfileSpeedWarning, :FitFailedWarning)
end

# lane adapter-split-key: a fit on rows x outputs labels answers a split method (split_by_attribute) as one (n, k_j)
# view per output, k_j the core's counts; one output answers the whole (n, k) matrix
LIGHT && @testset "split outputs: one (n, k_j) array per output (split_by_attribute)" begin
    for (k, case) in enumerate(SPLIT_CASES)
        conf_at("S $k $(case.estimator).$(case.method)")  # (the one comparable unit, above)
        X = permutedims(reshape(case.x, case.cols, case.rows))
        Y = permutedims(reshape(case.y, case.outputs, case.rows))
        method = getfield(Mojolearn, Symbol(case.method))
        # lane fault-arms (2026-12-09): a META made from a nested base (MultiOutputClassifier(estimator = ...)): the base
        # made with its defaults and handed over (the core clones it at construction)
        nested = get(case, :nested, nothing)
        kw = nested === nothing ? Pair{Symbol,Any}[] :
             Pair{Symbol,Any}[Symbol(nested[1]) => model_of(nested[2], Pair{Symbol,Any}[])]
        fitted = fit!(model_of(case.estimator, kw), X, Y)
        parts = method(fitted, X)
        @test parts isa AbstractVector && length(parts) == case.outputs
        @test [size(p) for p in parts] == [(case.rows, k) for k in case.counts]
        get(case, :whole, true) || continue  # a META fits a 2-D label matrix only: no one-output answer
        whole = method(fit!(model_of(case.estimator, Pair{Symbol,Any}[]), X, Y[:, 1]), X)
        @test whole isa AbstractMatrix && size(whole) == (case.rows, case.counts[1])
    end
end
