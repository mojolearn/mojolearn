# SPDX-License-Identifier: Apache-2.0
#
# Pkg.test() of the Julia adapter. Every testset is in test/testsets.jl, included inside ONE outer testset, so a failing
# testset is recorded and the next one still runs; the outer one prints every testset's counts and fails at the end
# when any failed (lane r8-jrlo, round 8: each testset was top level, and the first one with a failure threw "Some
# tests did not pass" and ended the file, so the 30-odd testsets after it never ran). `include` evaluates the file at
# the top level of Main (its consts, functions and `using` lines are global as before); only the testsets nest.
#
# THE PARALLEL PLAN (hard rule; wave 5: box job cpc1-0084 ran every case in one process for 1414 s). The units are
# independent (each conformance case, public function and member record makes its own models), and the Test stdlib
# and the library's per-process operation lock make a PROCESS the unit of parallel work: this file starts `workers`
# copies of itself at once, each with MOJOLEARN_JL_SHARD = "<shard>/<workers>" (testsets.jl deals the units out
# round-robin and runs the light testsets in shard 0), waits for all, prints each shard's output in shard order and
# fails when any shard failed. workers = the cores this process may use (Sys.CPU_THREADS), capped by the free memory
# at MOJOLEARN_JL_WORKER_GB per worker (default 2: one Julia process with the library loaded and the case file read;
# an estimate to be replaced by the box's measured peak per worker), or MOJOLEARN_JL_WORKERS when set. One worker
# runs the file in this process, as before.

using Test

if haskey(ENV, "MOJOLEARN_JL_SHARD")
    # a shard (started below): its share of the units
    @testset "Mojolearn.jl (shard $(ENV["MOJOLEARN_JL_SHARD"]))" begin
        include("testsets.jl")
    end
else
    per_worker_gb = parse(Float64, get(ENV, "MOJOLEARN_JL_WORKER_GB", "2"))
    by_memory = max(1, floor(Int, Sys.free_memory() / (per_worker_gb * 2^30)))
    workers = haskey(ENV, "MOJOLEARN_JL_WORKERS") ? parse(Int, ENV["MOJOLEARN_JL_WORKERS"]) :
              max(1, min(Sys.CPU_THREADS, by_memory))
    println("julia tests: $workers worker processes (cores $(Sys.CPU_THREADS), free memory for $by_memory at ",
            "$per_worker_gb GB each)")
    if workers <= 1
        @testset "Mojolearn.jl" begin
            include("testsets.jl")
        end
    else
        # each shard is this Julia with this process's options (Base.julia_cmd: check-bounds, coverage) and this test
        # environment (the active project and the load path Pkg.test set), its output kept in its own file
        logs = [tempname() for _ in 1:workers]
        ios = [open(l, "w") for l in logs]  # (one stream per shard: its stdout and stderr in the order written)
        procs = map(0:workers - 1) do shard
            cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no $(@__FILE__)`
            env = merge(ENV, Dict("MOJOLEARN_JL_SHARD" => "$shard/$workers"))
            run(pipeline(setenv(cmd, env); stdout = ios[shard + 1], stderr = ios[shard + 1]); wait = false)
        end
        foreach(wait, procs)
        foreach(close, ios)
        @testset "Mojolearn.jl ($workers shards)" begin
            for (shard, p) in enumerate(procs)  # driver-loop: over the shards' outputs, in order, once
                println("==== shard $(shard - 1) of $workers (exit $(p.exitcode))")
                print(read(logs[shard], String))
                @test success(p)
                rm(logs[shard]; force = true)
            end
        end
    end
end
