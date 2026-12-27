# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# Pkg.test("Mojolearn"), over the library the package loads:
#   - the native library (the one Pkg installed, or the one MOJOLEARN_LIB_DIR names): the package fits and uses one
#     model, KMeans with 2 clusters over two groups of 3 rows, with values known without running anything: the two groups
#     are the two clusters, two new points near each group are predicted into it, and the centers are the groups' means
#     (1/3, 1/3) and (31/3, 31/3). What the core computes is checked by verify, through the C functions. The release's
#     install check runs this in a clean depot (tools/ops/install_checks.sh, the julia unit);
#   - the stand-in library, which computes nothing and answers every call from a table (tools/ops/stand_in_build.sh):
#     the adapter's forms, test/stub_forms.jl and test/stub_forms_typed.jl, what is sent and how answers are read. The
#     `julia` job of .github/workflows/light-checks.yml runs this, with coverage.
using Test
using Mojolearn

if mojolearn_version() == "0.0.0+stub"   # the version the stand-in answers
    # a module each: both files name their own helpers
    @eval module Forms
        include("stub_forms.jl")
    end
    @eval module TypedForms
        include("stub_forms_typed.jl")
    end
else
    @testset "Mojolearn loads its library, fits and predicts" begin
        @test mojolearn_version() == Mojolearn._PACKAGE_VERSION
        X = Float32[0 0; 0 1; 1 0; 10 10; 10 11; 11 10]   # 6 rows, 2 features, two groups
        model = KMeans(n_clusters = 2, random_state = 0)
        fit!(model, X)
        labels = predict(model, X)
        @test length(labels) == 6
        @test sort(unique(labels)) == [0, 1]              # clusters numbered from 0
        @test labels[1] == labels[2] == labels[3]
        @test labels[4] == labels[5] == labels[6]
        @test labels[1] != labels[4]
        near = predict(model, Float32[0.5 0.5; 10.5 10.5])
        @test near[1] == labels[1] && near[2] == labels[4]
        # the centers, in whatever order the fit numbered the clusters: each coordinate of each center is a group's mean
        @test isapprox(sort(vec(Float64.(model.cluster_centers_))), [1 / 3, 1 / 3, 31 / 3, 31 / 3]; atol = 1e-4)
        close(model)
    end
end
