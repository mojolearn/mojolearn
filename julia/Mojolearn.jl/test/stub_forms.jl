# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# THE LIGHT FORMS TEST of the Julia adapter (lane w18-stub, 2026-12-12): the package over the STUB core library
# (src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own and named by
# MOJOLEARN_LIB_DIR, the variable the package already reads). No estimator math, no fixture: what the adapter SENDS is
# checked in the stub's record of the call (stub_last_call by ccall, and stub.echo's TEXT output), what it READS in the
# canned answers of the stub's functions. Pkg.test() runs it when the library it loads is the stand-in
# (test/runtests.jl); without Pkg.test:
#
#     bash tools/ops/adapter_forms.sh julia
#
# which develops the package into a project environment of its own run (nothing is written into julia/Mojolearn.jl)
# and runs this file there with `julia --project=<that environment>`.
#
# What it cannot catch: anything the core computes or decides (that stays with the conformance cases).

using Test
using Mojolearn
using SparseArrays: sparse  # (lane w481: a sparse X's transform and fit_transform; loads MojolearnSparseArraysExt)
const ML = Mojolearn

stubcall(path; arrays = NamedTuple(), values = NamedTuple()) =
    ML._function_call(ML._resolve!(ML._Function(path)), arrays, values, NamedTuple())

function last_call()
    lib = ML._LIB[]
    fn = ML.Libdl.dlsym(lib, :stub_last_call)
    n = Ref{Int64}(0)
    @assert ccall(fn, Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), C_NULL, 0, n) == 0
    buf = Vector{UInt8}(undef, n[] + 1)
    @assert ccall(fn, Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), buf, length(buf), n) == 0
    return String(buf[1:n[]])
end

live_states() = ccall(ML.Libdl.dlsym(ML._LIB[], :stub_live_states), Int64, ())

echo(; arrays = NamedTuple(), values = NamedTuple()) = stubcall("stub.echo"; arrays, values)

# lane w687: a DLPack deleter that counts its calls (a C function pointer: @cfunction of a top-level function)
const _DLPACK_DELETED = Ref(0)
_dlpack_count_delete(::Ptr{Cvoid}) = (_DLPACK_DELETED[] += 1; nothing)

function line(record::AbstractString, head::AbstractString)
    for l in split(record, '\n')
        startswith(l, head * " ") && return String(l)
    end
    error("no line $(repr(head)) in the record:\n$record")
end

@testset "Mojolearn.jl light forms (stub library)" begin
    @testset "the library is the stub" begin
        @test ML.mojolearn_version() == "0.0.0+stub"
        # no name pattern of the adapter's own: the selector refuses a name that is no installed library; a directory
        # without the selector takes the explicit name as given
        @test !isdefined(ML, :_LIB_NAME)
        @test ML._choose_library(mktempdir(), "mojolearn_core_not_a_column") == "mojolearn_core_not_a_column"
    end

    @testset "arrays sent" begin
        m = [1.0 2.0 3.0; 4.0 5.0 6.0]   # Julia's column-major matrix
        rec = echo(arrays = (a = m,))
        @test rec == last_call()
        l = line(rec, "array a")
        @test occursin("dtype=F64", l) && occursin("rank=2 shape=2x3", l) && occursin("sum=21", l) &&
              occursin("row0=1,2,3", l)
        l = line(echo(arrays = (a = permutedims(m),)), "array a")   # its transpose: 3 x 2
        @test occursin("shape=3x2", l) && occursin("row0=1,4", l)
        l = line(echo(arrays = (a = view(m, :, 1:2:3),)), "array a")   # a strided view
        @test occursin("shape=2x2", l) && occursin("row0=1,3", l) && occursin("sum=14", l)
        for (T, name) in ((Float32, "F32"), (Int32, "I32"), (Int64, "I64"), (UInt8, "U8"), (Float16, "F16"),
                          (Int8, "I8"), (Int16, "I16"), (UInt16, "U16"), (UInt32, "U32"), (UInt64, "U64"),
                          (Bool, "BOOL"), (ComplexF32, "C64"), (ComplexF64, "C128"))
            l = line(echo(arrays = (a = T[1, 0, 1],)), "array a")
            @test occursin("dtype=$name ", l) && occursin("sum=2", l)
        end
        l = line(echo(arrays = (a = 2.5, b = reshape(collect(0.0:7.0), 2, 2, 2))), "array a")
        @test occursin("rank=0", l) && occursin("sum=2.5", l)
        @test occursin("rank=3 shape=2x2x2", line(last_call(), "array b"))
        @test occursin("bytes=5 texts=x|yy", line(echo(arrays = (a = ["x", "yy"],)), "array a"))
        # a text holding a NUL is the core's to refuse (lane w712): sent with the byte count that shows it
        @test occursin("shape=2 bytes=6", line(echo(arrays = (a = ["a", "b\0c"],)), "array a"))
    end

    @testset "values sent" begin
        rec = echo(values = (alpha = 0.5, n = 3, name = "hi", flag = true, nothing_ = nothing, pair = (1.0, 2.0)))
        @test occursin("kind=FLOAT", line(rec, "value alpha")) && occursin("number=0.5", line(rec, "value alpha"))
        @test occursin("kind=INT", line(rec, "value n")) && occursin("integer=3", line(rec, "value n"))
        @test occursin("text=hi", line(rec, "value name"))
        @test occursin("kind=BOOL", line(rec, "value flag"))
        @test occursin("kind=NONE", line(rec, "value nothing_"))
        @test occursin("sum=3", line(rec, "value pair"))
        # lane w712: a list of models' names described with their byte count, so one may hold the unit separator
        l = line(echo(values = (steps = ["a\x1fb" => ML.KMeans(), "c" => ML.KMeans()],)), "value steps")
        @test occursin("kind=ESTIMATOR_LIST", l) && occursin("count=2 bytes=6", l)
    end

    @testset "every dtype read" begin
        d = stubcall("stub.dtypes")
        @test d.f32 == Float32[1.5, -2.0] && eltype(d.f32) == Float32
        @test d.f64 == [1.5, -2.0]
        @test d.i32 == Int32[7, -3] && d.i64 == [2^40, -3]
        @test d.u8 == UInt8[0, 255]
        @test d.f16 == Float16[1.5, -2.0]
        @test d.i8 == Int8[-128, 127] && d.i16 == Int16[-32768, 32767]
        @test d.u16 == UInt16[0, 65535] && d.u32 == UInt32[0, 4294967295] && d.u64 == UInt64[0, typemax(UInt64)]
        # (lane w712: the core's bytes are Julia's Bools as they are; indexed and broadcast as any AbstractArray{Bool})
        @test d.bool isa Array{Bool} && d.bool == [true, false]
        @test [3, 4][d.bool] == [3] && (.!d.bool) == [false, true]
        @test d.c64 == ComplexF32[1 + 2im, 3 - 4im] && d.c128 == ComplexF64[1 + 2im, 3 - 4im]
        @test d.text == ["a", "bc", ""]
        @test d.datetime !== nothing && d.timedelta !== nothing
        @test d.none === nothing
    end

    @testset "scalar, dst, absent, rank 3, zero width" begin
        r = stubcall("stub.ranks")
        @test r.r0 == 1.5
        @test r.r1 == [1.0, 2.0, 3.0]
        @test r.r2 == Float32[1 2 3; 4 5 6]
        @test size(r.r3) == (2, 2, 2) && r.r3[2, 2, 2] == 7.0 && r.r3[1, 1, 2] == 1.0
        @test r.absent === nothing
        @test size(r.zw) == (2, 0)
    end

    @testset "nested, sparse, byte strings, label forms" begin
        n = stubcall("stub.nested")
        @test n.a isa Tuple && n.a[1] == [1.0, 2.0] && n.a[2] == "x"
        @test n.b[:k] == 7 || n.b["k"] == 7
        s = stubcall("stub.sparse")
        @test s !== nothing
        # lane w791: the answer goes back in as it is (splu's L and U to splu_solve): one descriptor of its own parts
        m = s isa NamedTuple && haskey(s, :m) ? s.m : s
        back = echo(arrays = (a = m,))
        @test occursin("layout=sparse format=csr rows=2 cols=3 nnz=3", back)
        @test occursin("counts=3,3,3", back)
        items = stubcall("stub.bytes")
        @test length(items) == 2 && Vector{UInt8}(items[1]) == UInt8['a', 0x00, 'b'] && isempty(items[2])
        l = stubcall("stub.labels")
        @test l.fixed == ["cat", "dog"] && l.objects == ["cat", "dog"]
    end

    @testset "a state handle returned by a function, warnings, error words" begin
        before = live_states()
        # the core's form of a function's NEW state (lane w22-tools): a scalar int64 handle word (the generated function
        # adopts it by its handle_family), owned by the caller and freed once
        model = stubcall("stub.state")
        h = Int64(model isa NamedTuple ? first(values(model)) : model)
        @test h > 0
        @test live_states() == before + 1
        @test ccall(ML.Libdl.dlsym(ML._LIB[], :mojolearn_member_free), Int64, (Int64, Int64), 0, h) == 0
        @test live_states() == before
        @test_logs (:warn, "stub warning one") (:warn, "stub warning two") match_mode = :any stubcall("stub.warn")
        for word in ("ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "NotImplementedError",
                     "RuntimeError", "NotFittedError", "MemoryError", "UnsupportedModel")
            e = try
                stubcall("stub.refuse"; values = (kind = word,))
                nothing
            catch err
                err
            end
            @test e isa ML.MojolearnError && e.kind == Symbol(word) && occursin("stub refusal of kind $word", e.text)
            @test e.code == get(ML._ERROR_KINDS, Symbol(word), "INTERNAL") && startswith(e.reason, "stub refusal of kind")
        end
        @test ML.MojolearnError(:NotFittedError, "own words").code == "NOT_FITTED"
        e = try
            stubcall("stub.refuse"; values = (kind = "", field = true))
            nothing
        catch err
            err
        end
        @test e isa ML.MojolearnError && e.kind == :Error && e.stub_field == "forty-two"
    end

    @testset "a refused set_params leaves the state" begin
        m = ML.KMeans(n_clusters = 3)
        @test occursin("integer=3", line(last_call(), "value n_clusters"))
        @test_throws ML.MojolearnError ML.set_params!(m; n_clusters = "refuse")
        p = ML.get_params(m)
        @test (haskey(p, "n_clusters") ? p["n_clusters"] : p[:n_clusters]) == 3
        ML.set_params!(m; n_clusters = 5)
        @test occursin("integer=5", line(last_call(), "value n_clusters"))
        before = live_states()
        close(m)
        @test live_states() == before - 1
    end

    # THE SIZING CALL: mojolearn_function_call_form is given the block the call takes, its addresses included (lane
    # w691, ABI 17), so each array's real rank, shape and ELEMENT dtype reach it: the stand-in reads a described array's
    # element dtype from its descriptor as the core does (every Julia array is described: its bare
    # MOJOLEARN_LAYOUT_STRIDED word was read as float32; this runtime's copy of the words is deleted)
    @testset "the sizing call carries each array's dtype" begin
        for (a, word, shape) in ((Bool[1 0 1; 0 1 1], "BOOL", "rank=2 shape=2x3"), ([1.0, 2.0, 3.0, 4.0], "F64", "rank=1 shape=4"),
                                 (Float16[1, 2], "F16", "rank=1 shape=2"), (view([1.0 2.0 3.0; 4.0 5.0 6.0], :, 1:2:3), "F64", "rank=2 shape=2x2"))
            echo(arrays = (a = a,))
            l = line(stubcall("stub.form"), "array a")
            @test occursin("dtype=$word", l) && occursin(shape, l)
        end
    end

    @testset "keywords: absent against empty, 2 against 2.0, NaN bits, dictionaries" begin
        rec = echo(arrays = (a = Float64[],))
        @test occursin("rank=1 shape=0", line(rec, "array a"))
        @test !occursin("array b", rec)
        rec = echo(values = (items = Float64[], nothing_ = nothing))
        @test !occursin("kind=NONE", line(rec, "value items"))
        @test occursin("kind=NONE", line(rec, "value nothing_"))
        rec = echo(values = (i = 2, f = 2.0))
        @test occursin("kind=INT", line(rec, "value i")) && occursin("integer=2", line(rec, "value i"))
        @test occursin("kind=FLOAT", line(rec, "value f")) && occursin("number=2 ", line(rec, "value f"))
        # the header's one form of an integer outside int64: UNTYPED | INT with its decimal spelling, a BIGINT node
        # inside a nested value; the adapter computes, wraps or refuses nothing (was a TEXT value)
        rec = echo(values = (big = big(2)^64 + 5, nested = Any[Any[typemax(UInt64)]]))
        @test occursin("kind=INT", line(rec, "value big")) && occursin("flags=1024", line(rec, "value big")) &&
              occursin("text=18446744073709551621", line(rec, "value big"))
        @test occursin("B18446744073709551615", line(rec, "value nested"))
        rec = echo(values = (nan = NaN, payload = reinterpret(Float64, 0x7ff8000000000001), zero = -0.0))
        @test occursin("bits=7ff8000000000000", line(rec, "value nan"))
        @test occursin("bits=7ff8000000000001", line(rec, "value payload"))
        @test occursin("bits=8000000000000000", line(rec, "value zero"))
        rec = echo(values = (numeric = Dict(1 => 0.5, 2 => 1.5), numbers = Dict("a" => 1.0, "b" => 2.0)))
        ln = line(rec, "value numeric")
        @test occursin("n:1=n:0.5;", ln) && occursin("n:2=n:1.5;", ln)   # (a Dict's order is its own)
        lt = line(rec, "value numbers")
        @test occursin("t:a=n:1;", lt) && occursin("t:b=n:2;", lt) && !occursin("=t:", split(lt, "map=")[end])
    end

    @testset "a fit's y [n] against [n, 1]" begin
        m = ML.LinearRegression()
        X = ones(3, 2)
        ML.fit!(m, X, [1.0, 2.0, 3.0])
        @test occursin("rank=1 shape=3", line(stubcall("stub.last"), "array y"))
        ML.fit!(m, X, reshape([1.0, 2.0, 3.0], 3, 1))
        @test occursin("rank=2 shape=3x1", line(stubcall("stub.last"), "array y"))
        close(m)
    end

    @testset "the text labels of several outputs" begin
        # a matrix of texts, of a text eltype or a wider one: its values column by column with its two extents; a rank-2
        # TEXT answer, written row by row, is a Matrix{String}
        m = ML.KNeighborsClassifier()
        y = ["a" "x"; "b" "yy"; "a" "x"]
        for labels in (y, Any["a" "x"; "b" "yy"; "a" "x"], Symbol.(y))
            ML.fit!(m, ones(3, 2), labels)
            l = line(stubcall("stub.last"), "array y")
            @test occursin("dtype=TEXT layout=F rank=2 shape=3x2", l) && occursin("texts=a|b|a|x|yy|x", l)
        end
        close(m)
        # a function's array (cross_val_predict's y, train_test_split's stratify) in the same form
        l = line(echo(arrays = (a = y,)), "array a")
        @test occursin("rank=2 shape=3x2", l) && occursin("texts=a|b|a|x|yy|x", l)
        @test ML._shaped_texts(["a", "x", "b", "yy", "a", "x"], 2, 3, 2) == y
        @test ML._shaped_texts(["a", "x"], 1, 2, 0) == ["a", "x"]
    end

    @testset "a position Julia gives goes as Julia holds it, from 1" begin
        # (2026-12-16) OrderedRMSE fit's permutation is marked "positions": the core takes the state's base 1 once
        # (src/core/index_base.mojo), so Julia shifts nothing: the stub's record shows the 1-based values sent
        m = ML.OrderedRMSE()
        ML.fit!(m, reshape(collect(1.0:10.0), 5, 2), collect(1.0:5.0); permutation = [3, 1, 5, 2, 4])
        @test occursin("items=3,1,5,2,4", line(stubcall("stub.last"), "value permutation"))  # as given, from 1
        close(m)
    end

    @testset "spatial_autocorr's genes go as Julia counts them, from 1 (first and last column)" begin
        # (2026-12-16) spatial_autocorr's genes are marked "positions" in and out: Julia sends them as it holds them
        # with "__index_base__" 1 and the core takes the 1 once (the refusals of 0, p + 1 and a negative are the
        # core's: tests/native/spatial_autocorr_genes_base_check.mojo)
        X = reshape(collect(1.0:12.0), 4, 3)
        conn = Float64[0 1 0 0; 1 0 1 0; 0 1 0 1; 0 0 1 0]
        ML.spatial_autocorr(X, conn; genes = [1, size(X, 2)])
        rec = last_call()
        @test occursin("rank=1 shape=2", line(rec, "array genes")) && occursin("sum=4", line(rec, "array genes"))
        @test occursin("integer=1", line(rec, "value __index_base__"))
    end

    @testset "a matrix value is read back column by column, ids go as they are held" begin
        # (lane w712a: the stand-in reads an array value back as 1 .. 6 in two rows, date-times as the ticks 1 .. 4 in
        # two rows, in the order the call's flags ask; Julia permutes nothing)
        m = ML.KMeans(init = [0.5 1.5 2.5; 3.5 4.5 5.5])
        @test ML.get_params(m, :init) == [1.0 2.0 3.0; 4.0 5.0 6.0]
        close(m)
        p = ML.ProphetForecaster(changepoints = [ML.Dates.DateTime(2020), ML.Dates.DateTime(2021)])
        @test ML.Dates.value.(ML.get_params(p, :changepoints)) == [1 2; 3 4]
        close(p)
        # a matrix of ids: described as Julia holds it, its first row 1, 2 (the core reads the rows in order)
        t = ML.BpeTokenizer()
        ML.decode_bytes(t, [1 2; 3 4])
        @test occursin("rank=2 shape=2x2", line(stubcall("stub.last"), "array X"))
        @test occursin("row0=1,2", line(stubcall("stub.last"), "array X"))
        close(t)
    end

    @testset "keyed states are a Dict by the numbers the core states" begin
        # (lane w712a: the canned group "attribute:fitters_": two new states, "@keys" int64 2 and 5)
        m = ML.CauseSpecificCoxFitter()
        ML.fit!(m, ones(3, 1), [1.0, 2.0, 3.0]; event_observed = [2.0, 5.0, 0.0])
        fitters = m.fitters_
        @test sort(collect(keys(fitters))) == [2, 5] && all(k -> k isa Integer, keys(fitters))
        @test all(f -> f isa ML.Estimator{:CoxPHFitter}, values(fitters))
        foreach(close, values(fitters))
        close(m)
    end

    @testset "a method output marked absent by the core is left out" begin
        # the stub's kneighbors leaves the distances out under return_distance=false and marks them 0 in "@present"
        nn = ML.NearestNeighbors(n_neighbors = 2)
        ML.fit!(nn, ones(3, 1))
        both = ML.kneighbors(nn, ones(2, 1))
        @test both.distances == Float32[0.5 1.5; 2.5 3.5]
        @test both.indices == [0 1; 2 3]
        only = ML.kneighbors(nn, ones(2, 1); return_distance = false)
        @test occursin("value return_distance", stubcall("stub.last"))
        @test only isa AbstractMatrix && only == [0 1; 2 3]
        close(nn)
    end

    @testset "a model from bytes and from a path" begin
        m = ML.KMeans(n_clusters = 2)
        bytes = ML.save_model(m)
        a = ML.load_model(ML.Estimator{:KMeans}, bytes)
        rec_bytes = last_call()
        path = tempname()
        write(path, bytes)
        b = ML.load_model(ML.Estimator{:KMeans}, path)
        rec_path = last_call()
        rm(path; force = true)
        @test startswith(rec_bytes, "load ") && occursin("class=KMeans", rec_bytes)
        @test rec_bytes == rec_path
        foreach(close, (m, a, b))
    end

    @testset "handles: 64 bits, freed once, a freed or unknown handle refused, tasks" begin
        counts() = (c = stubcall("stub.counts"); (Int64(c.live), Int64(c.double_frees)))
        live, doubles = counts()
        f = ML._resolve!(ML._Function("stub.big_state"; handles = Dict("model" => (0, ""))))
        model = ML._function_call(f, NamedTuple(), NamedTuple(), NamedTuple())
        @test model isa ML.Estimator && model.handle > 2^53
        @test counts() == (live + 1, doubles)
        close(model)
        close(model)   # (a second close frees nothing)
        k = ML.KMeans()
        @test k.handle > 2^32
        close(k)
        @test_throws Exception ML.get_params(k)
        @test counts() == (live, doubles)
        @test_throws Exception ML._state_class_name(12345)   # a handle this library never made
        got = fetch.([Threads.@spawn(line(echo(values = (n = j,)), "value n")) for j in 1:8])
        @test got == ["value n kind=INT integer=$j" for j in 1:8]
    end

    # (wave 32, as python_capi/tests/test_stub_forms.py and go stub_forms_test.go) THE ONE-CALL CONSTRUCTION
    # (`_construct_any`'s block and x, mojolearn_estimator_new_with_block): the named block arrays, x and the values in
    # one call, the state owned and freed once; an unnamed block is one call too; a refused construction makes no state
    @testset "a construction with an array block and x is one call" begin
        T = ML.Estimator{:StubBlock}
        before = live_states()
        w = Float32[1 2; 3 4]
        m = ML._construct_any(T, "StubBlock", String[], (alpha = 4,), NamedTuple();
                              block = ["weights" => w, "bias" => Int64[5, 6, 7]], x = [1.0 2.0 3.0])
        rec = last_call()
        @test startswith(rec, "construct StubBlock")
        @test live_states() == before + 1
        lw = line(rec, "array weights")
        @test occursin("dtype=F32", lw) && occursin("rank=2", lw) && occursin("shape=2x2", lw) && occursin("sum=10", lw)
        @test occursin("rank=1", line(rec, "array bias")) && occursin("sum=18", line(rec, "array bias"))
        @test occursin("shape=1x3", line(rec, "array x")) && occursin("sum=6", line(rec, "array x"))
        @test occursin("integer=4", line(rec, "value alpha"))
        close(m)
        @test live_states() == before
        u = ML._construct_any(T, "StubBlock", String[], NamedTuple(), NamedTuple(); block = ["" => w])
        @test occursin("dtype=F32", line(last_call(), "array"))  # (no key: the line is "array  dtype=...")
        close(u)
        @test live_states() == before
        @test_throws ML.MojolearnError ML._construct_any(T, "StubBlock", String[], (alpha = "refuse",), NamedTuple();
                                                         block = ["weights" => w])
        @test live_states() == before
    end
    @testset "a DLPack tensor goes into a block as itself and is freed once (lane w687)" begin
        # a CPU DLPack 0.x tensor (kDLCPU: the same entry the core serves for a CUDA / ROCm one) laid out in Julia
        # memory under the standard's layout: data, device (type 1, id 0), ndim | dtype (kDLFloat 32 bits, 1 lane),
        # shape, strides NULL, byte_offset 0, manager_ctx, deleter
        T = ML.Estimator{:StubBlock}
        w = Float32[1, 2, 3, 4]
        shape = Int64[2, 2]
        deleted = _DLPACK_DELETED
        deleted[] = 0
        del = @cfunction(_dlpack_count_delete, Cvoid, (Ptr{Cvoid},))
        words = Int64[Int64(UInt(pointer(w))), Int64(1), Int64(2) | (Int64(2) << 32) | (Int64(32) << 40) | (Int64(1) << 48),
                      Int64(UInt(pointer(shape))), 0, 0, 0, Int64(UInt(del))]
        GC.@preserve w shape words begin
            owner = ML.DLPackOwner(Ptr{Cvoid}(pointer(words)))
            m = ML._construct_any(T, "StubBlock", String[], NamedTuple(), NamedTuple(); block = ["weights" => owner])
            lw = line(last_call(), "array weights")
            @test occursin("layout=dlpack", lw) && occursin("dtype=F32", lw) && occursin("shape=2x2", lw) &&
                  occursin("sum=10", lw)
            @test deleted[] == 0  # borrowed for the call: the core never calls the deleter
            close(m)
            close(owner)
            close(owner)  # a second close does nothing
            @test deleted[] == 1
        end
    end
end

# ---- THE ADAPTER'S OWN PACKING, moved from the deleted test/testsets.jl (no core call, no library: what Julia builds
# before the call, read back from the built values and descriptors)

@testset "explicit folds: (train, test) pairs travel as ONE TREE, rows as given, unmarked" begin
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

@testset "a value of a type the core does not take goes over as a TREE_OTHER leaf, never refused here" begin
    # the core refuses it outside digest's value (src/capi/mojolearn_core_capi.mojo `_c_named_into`); Julia only
    # names its type
    v = Mojolearn._Named()
    Mojolearn._pack!(v, "alpha", 1 + 2im)
    @test v.kinds[end] == Mojolearn._VALUE_TREE
    @test v.integers[end] == 1 && v.handles[end][1] == Mojolearn._TREE_OTHER
    Mojolearn._pack!(v, "grid", Dict("alpha" => [1.0, 2im]))
    @test v.kinds[end] == Mojolearn._VALUE_TREE
    @test Mojolearn._TREE_OTHER in v.handles[end][1:2:end]
end

@testset "a window's (name, parameters) tuple is one TREE of its items" begin
    # lane w783: the core reads it as the window (core/member_untyped.mojo `named_tuples_given`)
    v = Mojolearn._Named()
    Mojolearn._pack!(v, "window", ("general_cosine", [1.0, 2.0, 4.0]))
    @test v.kinds[end] == Mojolearn._VALUE_TREE
    words = v.handles[end]
    @test words[1] == Mojolearn._TREE_TUPLE | (2 << 8) && words[3] & 255 == 3
    @test words[5] == Mojolearn._TREE_LIST | (3 << 8) && v.integers[end] == 6
end

@testset "a described float32 array of a construction is lent and pinned with its descriptor" begin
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

@testset "the table X: numbers by descriptor, text as CELLS, categoricals as CODES from 1 (lane forms-c)" begin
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
        # (a wide unsigned cell carries its own UInt64 bits: the core rounds it, capi MOJOLEARN_CELL_WIDE)
        @test w[1] == 7 && reinterpret(Float64, w[2]) == 2.5 && reinterpret(UInt64, w[4]) == typemax(UInt64)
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

# an array given for in-place use that is not Vector{Float32} goes as Julia holds it (a described Float64 array); the
# core refuses it in its words. (The adapter's own refusal, "must provide writable row-major Float32 storage", is
# deleted.) A Vector{Float32} is still lent by pointer with MOJOLEARN_ARRAY_INOUT
@testset "an INOUT array of another dtype is handed over unchanged; the core decides" begin
    data, rank, shape, dtype = Mojolearn._writable_array([1.0, 2.0, 3.0], "params")
    @test rank == 1 && shape == Int64[3] && dtype == Mojolearn._LAYOUT_STRIDED
    p = Float32[1, 2, 3]
    data, rank, shape, dtype = Mojolearn._writable_array(p, "params")
    @test data === p && dtype == (Mojolearn._DTYPE_F32 | Mojolearn._ARRAY_INOUT)
end

# lane forms-c item 2 (ABI 15): every notice category the header names has its Python class (1 .. 9)
@testset "notice categories 1 .. 9 (DataConversionWarning, DeprecationWarning, ComplexWarning, NumericProfileSpeedWarning, FitFailedWarning, OptimizeWarning)" begin
    @test Mojolearn._NOTICE_CATEGORIES == (:UserWarning, :RuntimeWarning, :UndefinedMetricWarning,
                                           :DataConversionWarning, :DeprecationWarning, :ComplexWarning,
                                           :NumericProfileSpeedWarning, :FitFailedWarning, :OptimizeWarning)
end


# THE VERIFY'S FORMS: the verify entry sends every lane and the tamper flag as given and reads every row of the report
# and of the coverage (the stub's canned two-lane report, its second lane DIFFERS under the tamper flag)
@testset "the verify call and its rows" begin
    fields = ("lane", "kind", "outcome", "digest", "expected", "text")
    for (flags, outcome) in ((Int64(0), [0, 0]), (Int64(1), [0, 1]))
        cols = Mojolearn._verify_columns(false, flags, fields)
        @test startswith(last_call(), "verify_run lane=-1 flags=$flags")
        @test collect(String, cols["lane"]) == ["StubEstimator", "stub.function"]
        @test Int.(collect(cols["outcome"])) == outcome
        @test length(cols["digest"]) == 2 && length(cols["text"]) == 2
    end
    # the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its lane to
    # mojolearn_verify_run; an unknown name refused by the core
    rows = Mojolearn.mojolearn_verify(test = "stub.function")
    @test startswith(last_call(), "verify_run lane=1 flags=0")
    @test collect(rows.lane) == ["StubEstimator", "stub.function"]
    @test_throws Mojolearn.MojolearnError Mojolearn.mojolearn_verify(test = "no_such_test")
    @test startswith(last_call(), "verify_find no_such_test")
    cov = Mojolearn._verify_columns(true, Int64(0), ("name", "lane"))
    @test startswith(last_call(), "verify_coverage")
    @test collect(String, cov["name"]) == ["StubEstimator"] && Int.(collect(cov["lane"])) == [1]
end

# lane w481: a sparse X's transform and fit_transform! are each ONE call with no dst and a RESULT ("out dst=0 result=1"
# in the stand-in's record), answered in X's sparse form from the RESULT's parts (the stand-in's canned group
# "sparse_same"). fit_transform! sized a dense dst, which the core refuses for a sparse X.
@testset "transform and fit_transform! of a sparse X: no dst, a RESULT, a sparse answer" begin
    X = sparse([1, 1, 2], [1, 3, 2], [1.0, 2.0, 3.0], 2, 3)
    m = ML.Log1pTransformer()
    for (what, op, run) in (("fit_transform!", ML._OP_FIT, () -> ML.fit_transform!(m, X)),
                            ("transform", ML._OP_TRANSFORM, () -> ML.transform(m, X)))
        out = run()
        rec = last_call()
        @test startswith(rec, "member op=$(op)\n")
        @test line(rec, "out") == "out dst=0 result=1"
        @test Matrix(out) == [0.5 0.0 1.5; 0.0 2.5 0.0]
    end
    @test getfield(m, :fitted)
    close(m)
end

# audit w656a (SCIPY_NUMPY_ALIGNMENT T9): a frozen distribution's method makes exactly the C call of its function form
# with the held arguments (the same record), so its answer is that call's, bit for bit; a held shape parameter too
@testset "a frozen distribution makes its function form's call" begin
    x = [0.0, 1.0, 2.0]
    ML.StatsNorm.cdf(x; loc = [1.0], scale = [2.0])
    want = last_call()
    d = ML.StatsNorm.Frozen(; loc = [1.0], scale = [2.0])
    ML.StatsNorm.cdf(d, x)
    @test last_call() == want
    @test startswith(want, "function stats.norm.cdf\n")
    ML.StatsT.logsf(x, [3.0]; loc = [0.5])
    want = last_call()
    ML.StatsT.logsf(ML.StatsT.Frozen([3.0]; loc = [0.5]), x)
    @test last_call() == want
    @test startswith(want, "function stats.t.logsf\n")
    # lane w705b: a method of no own argument, of an array, of optional arrays and of values
    ML.StatsNorm.mean(; loc = [1.0], scale = [2.0])
    want = last_call()
    ML.StatsNorm.mean(d)
    @test last_call() == want
    @test startswith(want, "function stats.norm.mean\n")
    ML.StatsNorm.interval([0.9]; loc = [1.0], scale = [2.0])
    want = last_call()
    ML.StatsNorm.interval(d, [0.9])
    @test last_call() == want
    ML.StatsNorm.expect(; loc = [1.0], scale = [2.0], lb = [0.0])
    want = last_call()
    ML.StatsNorm.expect(d; lb = [0.0])
    @test last_call() == want
    ML.StatsNorm.rvs(; loc = [1.0], scale = [2.0], size = 3, random_state = 7)
    want = last_call()
    ML.StatsNorm.rvs(d; size = 3, random_state = 7)
    @test last_call() == want
    @test startswith(want, "function stats.norm.rvs\n")
    @test_throws MethodError ML.StatsNorm.Frozen(; locc = [1.0])  # a wrong name refused at construction
end

# lane w779: an interpolator object makes its functions' calls with the data it holds; an argument of the call that is
# also held stands for the held one when it is given
@testset "an interpolator object makes its functions' calls" begin
    ip = ML.Interpolate
    x, y, t = [0.0, 1.0, 3.0], [0.0, 10.0, 30.0], [0.5, 2.0]
    @test !isdefined(ip, :interp1d_values)  # (the body of interp1d's one method: called by its path, no function)
    stubcall("interpolate.interp1d_values"; arrays = (x = x, y = y, xnew = t),
             values = (kind = "nearest", assume_sorted = true))
    want = last_call()
    s = ip.interp1d(x, y; kind = "nearest", assume_sorted = true)
    s(t)
    @test last_call() == want
    @test startswith(want, "function interpolate.interp1d_values\n")
    @test s.x === x
    axes, v, at = [[0.0, 1.0], [0.0, 1.0]], [1.0 2.0; 3.0 4.0], [0.5 0.5]
    g = ip.RegularGridInterpolator(axes, v; method = "nearest")
    for (given, word) in (((at,), "nearest"), ((at, "linear"), "linear"), ((at, nothing), "nearest"))
        ip.interpn(axes, v, at; method = word)
        want = last_call()
        g(given...)
        @test last_call() == want
    end
    @test_throws MethodError ip.interp1d(x, y; kinds = "nearest")
    @test_throws ArgumentError s(t, 1)
    @test_throws ArgumentError s(; xs = t)
    @test_throws ArgumentError s.derivative
end

# lane w785: a method that changes what the object holds (set_yi) answers the changed object, which then makes the calls of
# one made with the new values; the first one stays as it is
@testset "an interpolator object is changed into another" begin
    ip = ML.Interpolate
    x, y, z, t = [0.0, 1.0, 3.0], [0.0, 10.0, 30.0], [5.0, 6.0, 8.0], [0.5, 2.0]
    first_one, fresh = ip.BarycentricInterpolator(x, y), ip.BarycentricInterpolator(x, z)
    first_one(t)
    old = last_call()
    fresh(t)
    want = last_call()
    @test want != old && startswith(want, "function interpolate.barycentric_interpolate\n")
    changed = first_one.set_yi(z)
    @test startswith(last_call(), "function interpolate.barycentric_weights\n") && occursin("\narray yi ", last_call())
    @test changed.yi === z && first_one.yi === y
    changed(t)
    @test last_call() == want
    first_one(t)
    @test last_call() == old
end

# lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
# keep_feasible as given
@testset "a nonlinear constraint is sent whole" begin
    ML.NonlinearConstraint(fun = ML.UserObjective(program = "g.prog"), lb = 1.0, ub = [2.0, Inf], keep_feasible = true)
    rec = last_call()
    @test occursin("kind=ESTIMATOR", line(rec, "value fun")) && occursin("kind=FLOAT", line(rec, "value lb"))
    @test occursin(" count=2", line(rec, "value ub")) && occursin("kind=BOOL", line(rec, "value keep_feasible"))
end

# lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with them;
# one of the two that the call gives itself stands
@testset "a path object brings its knots and its interpolation" begin
    func = ML.UserObjective(program = "g.prog")
    path, z0, t = ML.Cde.LinearInterpolation([0.0, 1.0, 3.0]), [1.0], [0.0, 2.0]
    ML.Cde.cdeint(path.X, z0, t; func = func, grid_points = path.grid_points, interpolation = "linear")
    want = last_call()
    ML.Cde.cdeint(path, z0, t; func = func)
    rec = last_call()
    @test startswith(rec, "function cde.cdeint\n") && occursin("kind=ESTIMATOR", line(rec, "value func"))
    for head in ("array X", "array grid_points", "value interpolation")
        @test line(rec, head) == line(want, head)
    end
    @test occursin("text=linear", line(rec, "value interpolation"))
    ML.Cde.cdeint(path, z0, t; func = func, grid_points = [4.0, 5.0, 6.0, 7.0], interpolation = "cubic")
    rec = last_call()
    @test occursin("sum=22", line(rec, "array grid_points")) && occursin("text=cubic", line(rec, "value interpolation"))
end

# lane w813: a BFGS object is its strategy where a function takes an array; StateSpace's operators are its methods' calls,
# with another system, a number on either side, and alone
@testset "an object is its array and has its operators" begin
    rule = ML.Optimize.BFGS()
    ML.Optimize.rosen(rule.strategy)
    want = last_call()
    ML.Optimize.rosen(rule)
    @test last_call() == want && startswith(want, "function optimize.rosen\n")
    # (lane w819: a k-d tree, which holds no fit, is the points it was made of)
    points = [0.0 1.0; 2.0 3.0]
    ML.Optimize.rosen(points)
    want = last_call()
    ML.Optimize.rosen(ML.Spatial.KDTree(points))
    @test last_call() == want
    one_by_one = [1.0;;]
    a, b = (ML.Signal.StateSpace(one_by_one, one_by_one, one_by_one, one_by_one) for _ in 1:2)
    for (made, name) in ((() -> a * b, "series"), (() -> a + b, "parallel"), (() -> a - b, "difference"))
        made()
        @test startswith(last_call(), "function signal.system_$name\n") && occursin("\narray other_A ", last_call())
    end
    for (made, plain, name) in ((() -> a * 2.0, () -> a.scaled(2.0), "scaled"),
                                (() -> 2.0 * a, () -> a.scaled_output(2.0), "scaled_output"),
                                (() -> a / 2.0, () -> a.divided(2.0), "divided"),
                                (() -> 2.0 - a, () -> a.offset_from(2.0), "offset_from"),
                                (() -> -a, () -> a.negated(), "negated"))
        plain()
        want = last_call()
        made()
        @test last_call() == want && startswith(want, "function signal.system_$name\n")
    end
end
