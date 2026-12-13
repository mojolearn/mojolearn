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
# at the MEASURED peak per worker: each shard prints its peak resident set (Sys.maxrss) and this file appends the
# largest to MOJOLEARN_JL_PEAKS (one GiB value per run; tools/ops/adapter_tests_job.sh keeps it with the box's
# toolchains), and the next run takes the largest of the last three (lane w8-boxlock: it was an assumed 2 GB per
# worker). MOJOLEARN_JL_WORKER_GB overrides; 2 GB until a run has recorded a peak; MOJOLEARN_JL_WORKERS sets the count.
# One worker runs the file in this process, as before.

using Test

const MAXRSS_WORD = "MOJOLEARN_JL_MAXRSS"

if haskey(ENV, "MOJOLEARN_JL_SHARD")
    # a shard (started below): its share of the units, then its peak resident set for the parent's record
    try
        @testset "Mojolearn.jl (shard $(ENV["MOJOLEARN_JL_SHARD"]))" begin
            include("testsets.jl")
        end
    finally
        # the one comparable unit, once for this shard (testsets.jl `conf_report`; defined by its include, so called in
        # the latest world)
        isdefined(Main, :conf_report) && Base.invokelatest(getfield(Main, :conf_report))
        println(MAXRSS_WORD, " ", Sys.maxrss())
    end
else
    peaks_file = get(ENV, "MOJOLEARN_JL_PEAKS", "")
    # the largest of the last three recorded per-worker peaks (GiB), or nothing
    recorded = let vals = (isempty(peaks_file) || !isfile(peaks_file)) ? Float64[] :
                          filter(!isnothing, [tryparse(Float64, strip(l)) for l in eachline(peaks_file)])
        isempty(vals) ? nothing : maximum(vals[max(1, end - 2):end])
    end
    per_worker_gb, gb_from = haskey(ENV, "MOJOLEARN_JL_WORKER_GB") ?
        (parse(Float64, ENV["MOJOLEARN_JL_WORKER_GB"]), "MOJOLEARN_JL_WORKER_GB") :
        recorded === nothing ? (2.0, "not yet measured") : (recorded, "measured, $peaks_file")
    by_memory = max(1, floor(Int, Sys.free_memory() / (per_worker_gb * 2^30)))
    # THE CORES THIS PROCESS MAY USE (AGENTS.md part 1: the allocation, not the host's visible CPUs). Wave 10, box job
    # cpc1-0089: Sys.CPU_THREADS answered the host's 92 on a 32-core allocation, so 92 shards each compiled the test
    # code and the package's call path once (the per-shard fixed cost) and ran three to a core. The affinity mask
    # (`nproc`), capped by a cgroup v2 cpu.max quota; Sys.CPU_THREADS where neither can be read.
    cores = let n = Sys.CPU_THREADS
        if Sys.islinux()
            a = tryparse(Int, try readchomp(`nproc`) catch; "" end)
            a !== nothing && a > 0 && (n = min(n, a))
            q = try split(readchomp("/sys/fs/cgroup/cpu.max")) catch; String[] end
            if length(q) == 2 && q[1] != "max"
                quota, period = tryparse(Int, q[1]), tryparse(Int, q[2])
                quota !== nothing && period !== nothing && period > 0 && (n = min(n, max(1, cld(quota, period))))
            end
        end
        n
    end
    workers = haskey(ENV, "MOJOLEARN_JL_WORKERS") ? parse(Int, ENV["MOJOLEARN_JL_WORKERS"]) :
              max(1, min(cores, by_memory))
    println("julia tests: $workers worker processes (cores $cores of $(Sys.CPU_THREADS) visible, free memory for $by_memory at ",
            "$(round(per_worker_gb; digits = 2)) GB each, $gb_from)")
    record_peak(bytes) = isempty(peaks_file) || bytes <= 0 ||
        open(io -> println(io, round(bytes / 2^30; digits = 3)), peaks_file, "a")
    if workers <= 1
        try
            @testset "Mojolearn.jl" begin
                include("testsets.jl")
            end
        finally
            isdefined(Main, :conf_report) && Base.invokelatest(getfield(Main, :conf_report))  # (the one comparable unit)
            record_peak(Sys.maxrss())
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
        # the largest shard's peak resident set (bytes), read from the shards' outputs before any testset can throw
        peak = maximum(logs; init = 0) do l  # driver-loop: over the shards' outputs, once
            m = match(Regex(MAXRSS_WORD * " ([0-9]+)"), read(l, String))
            m === nothing ? 0 : parse(Int, m.captures[1])
        end
        record_peak(peak)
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
