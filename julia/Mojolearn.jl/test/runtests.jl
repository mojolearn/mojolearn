# SPDX-License-Identifier: Apache-2.0
#
# Pkg.test() of the Julia adapter. Every testset is in test/testsets.jl, included here inside ONE outer testset, so a
# failing testset is recorded and the next one still runs; the outer one prints every testset's counts and fails at the
# end when any failed (lane r8-jrlo, round 8: each testset was top level, and the first one with a failure threw
# "Some tests did not pass" and ended the file, so the 30-odd testsets after it never ran). `include` evaluates the
# file at the top level of Main (its consts, functions and `using` lines are global as before); only the testsets nest.

using Test

@testset "Mojolearn.jl" begin
    include("testsets.jl")
end
