# SPDX-License-Identifier: Apache-2.0
#
# Pkg.test() of the Julia adapter: replays the language-neutral conformance cases (capi/tests/conformance.json, as
# Julia data in conformance_generated.jl, written by tools/ops/gen_adapters.py --lang julia), then the runtime's own
# cases (handle release, error text, the copy rule, attributes, parameters, save / restore, nested estimators).
# Needs the core library: MOJOLEARN_LIB_DIR and MOJOLEARN_RUNTIME_LIB_DIR (see the README).
#
# Serial by nature: the Test stdlib records results per task and is not safe to drive from several threads, and the
# C library runs every family without MOJOLEARN_GIL_FREE one operation at a time per process anyway. Each case is a
# fit of a 12-row fixture (seconds for the whole table); the parallel unit, where one is wanted, is one Julia
# process per library column (CPU, a GPU column, fast), each its own `Pkg.test()`.

using Test
using Mojolearn
using Mojolearn: Estimator, MojolearnError

include("conformance_generated.jl")

const COLUMN = mojolearn_column()

# ---- helpers

fixture(case) = FIXTURES[case.fixture]
# the fixture's x is row-major (rows x cols)
case_x(fx) = permutedims(reshape(fx.x, fx.cols, fx.rows))
slot(est, name) = Mojolearn._METHODS[findfirst(s -> s.estimator == est && s.name == name, Mojolearn._METHODS)]
has_input(est, bit) = (slot(est, "fit").inputs & bit) != 0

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

# the first offered call of a fitted model (a call-stage refusal is raised there)
function first_call(m::Estimator{N}, X) where {N}
    for name in Mojolearn._methods(Estimator{N})
        s = slot(String(N), name)
        (s.op == Mojolearn._OP_PARTIAL_FIT || s.output == Mojolearn._OUTPUT.self ||
         s.output == Mojolearn._OUTPUT.scalar) && continue
        return Mojolearn._apply(m, s, X, nothing, nothing, NamedTuple())
    end
    error("$(N) offers no call")
end

# true when f() raises the core's refusal containing `text`
function refuses(f, text)
    try
        f()
    catch err
        if !(err isa MojolearnError)
            @error "not the core's refusal" expected = text got = sprint(showerror, err)
            return false
        end
        occursin(text, err.text) && return true
        @error "another refusal" expected = text got = err.text
        return false
    end
    @error "no refusal" expected = text
    return false
end

# ---- the conformance cases

@testset "the cases are of the package's schema" begin
    @test CONFORMANCE_SCHEMA_HASH == Mojolearn.SCHEMA_HASH
end

@testset "every estimator constructs with its defaults and refuses as the core does" begin
    for case in CASES
        fx = fixture(case)
        X = case_x(fx)
        est = case.estimator
        @test model_of(est, params_of(case)) isa Estimator
        case.param === nothing && continue      # a served estimator with no generic refusal: its other cases replay
        params = params_of(case, Symbol(case.param) => case.value)
        if case.stage == "construct"
            @test refuses(() -> model_of(est, params), case.text)
        elseif case.stage == "call"
            m = fit_case!(model_of(est, params), X, case_y(est, fx))
            @test refuses(() -> first_call(m, X), case.text)
        else
            @test refuses(() -> fit_case!(model_of(est, params), X, case_y(est, fx)), case.text)
        end
    end
end

@testset "an estimator the C path does not serve is refused by name" begin
    for (est, why) in SKIPPED
        why in ("c_pending", "unrouted") || continue
        @test_throws MojolearnError Mojolearn._construct(Estimator{Symbol(est)}, NamedTuple(), ())
    end
end

@testset "an unknown fit keyword, numeric labels in the core, a target axis" begin
    for case in CASES
        fx = fixture(case)
        X = case_x(fx)
        est = case.estimator
        y = case_y(est, fx)
        @test refuses(() -> fit_case!(model_of(est, params_of(case)), X, y; bogus = true), case.unknown_keyword)
        if case.labels
            # numeric labels: the core encodes them, predicts them back in the fit's eltype and keeps classes_
            for labels in (Float64.(fx.y_codes) .* 10, Int32.(fx.y_codes) .* Int32(10))
                fitted = fit!(model_of(est, params_of(case)), X, labels)
                @test fitted.classes_ == eltype(labels)[0, 10]
                @test eltype(fitted.classes_) == eltype(labels)
                p = predict(fitted, X)
                @test eltype(p) == eltype(labels)
                @test all(in((0, 10)), p)
                if "score" in Mojolearn._methods(typeof(fitted))
                    @test score(fitted, X, labels) ≈ count(p .== labels) / length(labels)
                end
            end
            # another numeric eltype is copied once into Int64 and encoded by the core; text labels are refused in
            # words before any core call (the core takes numeric labels through C)
            fitted = fit!(model_of(est, params_of(case)), X, Int8.(fx.y_codes))
            @test fitted.classes_ == Int64[0, 1]
            @test_throws ArgumentError fit!(model_of(est, params_of(case)), X, ["c$c" for c in fx.y_codes])
        end
        if case.targets > 0
            # the fit takes two targets; one prediction column per target where the estimator has a predict
            # (`targets` is set from the fit's y alone, tools/ops/gen_member_schema.py admit_cases: UMAP's supervised
            # fit takes a target axis and UMAP has no predict, as in Python); a predict the core has and the generated
            # wrappers do not offer is a failure
            Y = hcat(fx.y, 2 .* fx.y)
            fitted = fit!(model_of(est, params_of(case)), X, Y)
            if "predict" in Mojolearn._methods(typeof(fitted))
                @test size(predict(fitted, X)) == (fx.rows, 2)
            else
                @test !core_has(est, "predict")
            end
            if haskey(Mojolearn._attributes(typeof(fitted)), "intercept_")
                @test length(fitted.intercept_) == 2
            else
                @test refuses(() -> attribute(fitted, :intercept_),
                              "AttributeError: '$est' object has no attribute 'intercept_'")
            end
        end
    end
end

@testset "the column, device and numeric_mode by the library's rule, the fitted digest" begin
    @test COLUMN.device in (:cpu, :gpu)
    @test COLUMN.numeric_mode in (:identical, :fast)
    for case in CASES
        fx = fixture(case)
        X = case_x(fx)
        est = case.estimator
        y = case_y(est, fx)
        if case.digest && COLUMN.numeric_mode === :fast
            @test refuses(() -> fitted_digest(fit_case!(model_of(est, params_of(case)), X, y)),
                          "digest_ exists in identical mode only")
        elseif case.digest
            a = fitted_digest(fit_case!(model_of(est, params_of(case)), X, y))
            b = fitted_digest(fit_case!(model_of(est, params_of(case)), X, y))
            @test occursin(r"^[0-9a-f]{64}$", a)
            @test a == b
        end
        if case.device !== nothing
            key = Symbol(case.device.param)
            @test model_of(est, params_of(case, key => String(COLUMN.device))) isa Estimator
            other = COLUMN.device === :cpu ? "gpu" : "cpu"
            text = COLUMN.device === :cpu ? case.device.on_cpu : case.device.on_gpu
            bad = params_of(case, key => other)
            if case.device.stage == "construct"
                @test refuses(() -> model_of(est, bad), text)
            else
                @test refuses(() -> fit_case!(model_of(est, bad), X, y), text)
            end
        end
        if case.mode !== nothing
            key = Symbol(case.mode.param)
            other = COLUMN.numeric_mode === :fast ? "identical" : "fast"
            params = params_of(case, key => other)
            if COLUMN.numeric_mode === :fast && case.mode.stage == "call"
                m = fit_case!(model_of(est, params), X, y)
                @test refuses(() -> first_call(m, X), case.mode.on_fast)
            elseif COLUMN.numeric_mode === :fast
                @test refuses(() -> fit_case!(model_of(est, params), X, y), case.mode.on_fast)
            else
                # an identical library answers `fast` with its identical kernels: the fit runs
                @test fit_case!(model_of(est, params), X, y) isa Estimator
            end
        end
    end
end

# ---- the runtime's own cases

const XS = case_x(FIXTURES["shared"])

@testset "handle release: close is idempotent, a closed model refuses, the collector frees" begin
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
    @test err isa MojolearnError && err.kind === :ValueError && occursin("was closed", err.text)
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

@testset "errors: the core's text and its class word" begin
    e = MojolearnError("ValueError: n_clusters=0 should be >= 1")
    @test e.kind === :ValueError
    @test sprint(showerror, e) == "ValueError: n_clusters=0 should be >= 1"
    @test MojolearnError("no class word").kind === :Error
    @test_throws MojolearnError KMeans(n_clusters = 2, bogus_name = 1)   # the core's TypeError words
    err = try
        KMeans(n_clusters = 2, bogus_name = 1)
    catch e
        e
    end
    @test err.kind === :TypeError && occursin("bogus_name", err.text)
end

@testset "arrays: passed as they are, or copied once" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    p = predict(m, X)
    @test p isa Vector{Int32} && length(p) == size(X, 1)
    arg = Mojolearn._matrix_arg(X, "X")
    @test !arg.copied && (arg.dtype & Mojolearn._LAYOUT_COLUMN_MAJOR) != 0
    # row-major memory (the transpose of a Matrix): passed as it is, without the column-major flag
    rowmajor = PermutedDimsArray(permutedims(X), (2, 1))
    arg = Mojolearn._matrix_arg(rowmajor, "X")
    @test !arg.copied && (arg.dtype & Mojolearn._LAYOUT_COLUMN_MAJOR) == 0
    @test predict(m, rowmajor) == p
    # whole columns of a wider matrix: dense, passed as they are
    cols = view(hcat(X, X), :, 1:3)
    @test !Mojolearn._matrix_arg(cols, "X").copied
    @test predict(m, cols) == p
    # every other row of a taller matrix: strided with gaps, copied once
    tall = zeros(2 * size(X, 1), size(X, 2))
    tall[1:2:end, :] = X
    gappy = view(tall, 1:2:size(tall, 1), :)
    @test Mojolearn._matrix_arg(gappy, "X").copied
    @test predict(m, gappy) == p
    # float32 and integer matrices: passed as they are (the core casts once); Float16 / Bool: copied into Float64
    @test predict(m, Float32.(X)) == p
    @test !Mojolearn._matrix_arg(round.(Int64, 4 .* X), "X").copied
    @test Mojolearn._matrix_arg(Float16.(X), "X").copied
    @test Mojolearn._matrix_arg(X .> 0, "X").copied
    @test_throws ArgumentError predict(m, X[:, 1])
    # the training rows' output of fit_predict! is the fit's labels_
    labels = fit_predict!(KMeans(n_clusters = 2, random_state = 7), X)
    @test labels == m.labels_
end

@testset "attributes by name" begin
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

@testset "parameters: set_params! before the fit, get_params" begin
    X = XS
    m = KMeans(n_clusters = 2, random_state = 7)
    @test get_params(m, :n_clusters) == 2
    set_params!(m; n_clusters = 3)
    @test get_params(m, :n_clusters) == 3
    fit!(m, X)
    @test size(m.cluster_centers_, 1) == 3
    @test_throws MojolearnError set_params!(m; n_clusters = 2)   # a fitted state is refused in words
    @test get_params(m)[:n_clusters] == 3
    # a parameter not given: the core's default (scikit-learn's KMeans n_clusters=8, capi/mojolearn_api.json)
    @test get_params(KMeans(), :n_clusters) == 8
    # `nothing` is Python's None, sent as None (KMeans' init takes no None: the core refuses it at fit, in its words,
    # the conformance case of capi/tests/conformance.json); not passing init keeps "k-means++"
    @test get_params(KMeans(), :init) == "k-means++"
    @test refuses(() -> fit!(KMeans(n_clusters = 2, init = nothing), X), "got None")
    @test get_params(KMeans(init_centroids = nothing), :init_centroids) === nothing
end

@testset "save_state / restore_state" begin
    X = XS
    m = fit!(KMeans(n_clusters = 2, random_state = 7), X)
    saved = save_state(m)
    @test saved isa SavedState
    r = restore_state(saved)
    @test predict(r, X) == predict(m, X)
    COLUMN.numeric_mode === :identical && @test fitted_digest(r) == fitted_digest(m)
end

@testset "nested estimators are state handles; the core clones them" begin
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
        close(inner)                            # cloned at construction: the outer model does not need it
        outer isa Estimator && @test outer.handle != 0
    end
end

@testset "the public functions' conformance cases" begin
    for case in FUNCTION_CASES
        case.skip === nothing || continue
        # the generic case needs its fixture's arrays, which the language-neutral JSON does not carry yet
        @test_broken false
    end
end
