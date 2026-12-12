# SPDX-License-Identifier: Apache-2.0
#
# THE LIGHT FORMS TEST of the Julia adapter (lane w18-stub, 2026-12-12): the package over the STUB core library
# (src/capi/tests/stub/mojolearn_stub.c, built by tools/ops/adapter_forms.sh into a directory of its own and named by
# MOJOLEARN_LIB_DIR, the variable the package already reads). No estimator math, no fixture: what the adapter SENDS is
# checked in the stub's record of the call (stub_last_call by ccall, and stub.echo's TEXT output), what it READS in the
# canned answers of the stub's functions. Not part of Pkg.test() (test/runtests.jl does not include it):
#
#     julia --project=julia/Mojolearn.jl julia/Mojolearn.jl/test/stub_forms.jl
#
# What it cannot catch: anything the core computes or decides (that stays with the conformance cases).

using Test
using Mojolearn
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

function line(record::AbstractString, head::AbstractString)
    for l in split(record, '\n')
        startswith(l, head * " ") && return String(l)
    end
    error("no line $(repr(head)) in the record:\n$record")
end

@testset "Mojolearn.jl light forms (stub library)" begin
    @testset "the library is the stub" begin
        @test ML.mojolearn_version() == "0.0.0+stub"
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
        @test occursin("texts=x|yy", line(echo(arrays = (a = ["x", "yy"],)), "array a"))
    end

    @testset "values sent" begin
        rec = echo(values = (alpha = 0.5, n = 3, name = "hi", flag = true, nothing_ = nothing, pair = (1.0, 2.0)))
        @test occursin("kind=FLOAT", line(rec, "value alpha")) && occursin("number=0.5", line(rec, "value alpha"))
        @test occursin("kind=INT", line(rec, "value n")) && occursin("integer=3", line(rec, "value n"))
        @test occursin("text=hi", line(rec, "value name"))
        @test occursin("kind=BOOL", line(rec, "value flag"))
        @test occursin("kind=NONE", line(rec, "value nothing_"))
        @test occursin("sum=3", line(rec, "value pair"))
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
        @test d.bool == [true, false]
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
        end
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
end
