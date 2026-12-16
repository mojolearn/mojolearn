# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`pixi run check-host-parallel`: DEVIATION 5900's seam, host worker
threads compute in the caller's floating-point environment.

The oracle is the calling thread: `1.0 / 1.2e308` in float64 is the
subnormal 8.333333333333336e-309 there (the IEEE default). Every task of
`host_parallelize` must produce those bits, at every task count, and read
the caller's control word.

SEPARATION FIRST. The same division under plain `sync_parallelize` must
DIFFER from the oracle on at least one task (the runtime's workers flush),
or the fixture cannot tell the pinned spelling from the unpinned one and
the check refuses as VACUOUS. On a platform whose workers already run in
the caller's mode it is VACUOUS by construction, and says so; that is a
reach failure of this fixture there, never a pass.
"""
from std.os import abort
from std.memory import bitcast
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from std.time import perf_counter_ns

from max.algorithm import sync_parallelize

from core.host_parallel import (
    host_fp_env,
    host_in_region,
    host_nested_units,
    host_parallelize,
    host_parallelize_items,
    host_parallelize_pool_env,
    host_split_busy,
)
from core.host_predict_threads import host_predict_workers


def _bits(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


# FIT-SHAPED and SIDE BY SIDE (lane host-par, 2026-12-08). A host GBDT fit is
# trees x levels of small splits: per level, one histogram per feature (a fold
# over the rows in row order), then a serial read of the histograms. `_fit_like`
# is that loop. With `use_split` every level's feature split goes through
# `host_parallelize` with its work stated (rows x features x 2), so the grain,
# the ceiling and the budget decide its threads; without it the features run
# in order on the calling thread (the one-thread run). The digest folds every
# histogram cell of every level in a fixed order, so it must be the same bits
# either way and at any thread count. `run_at` (0: off) counts the threads
# running a feature item right now and keeps the maximum.
comptime _FIT_LEVELS = 6


@always_inline
def _run_enter(run_at: Int):
    if run_at == 0:
        return
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=run_at)
    var now = Atomic[Int64].fetch_add(p, Int64(1)) + 1
    var seen = Atomic.load[ordering=Ordering.ACQUIRE](p + 1)
    while now > seen:  # driver-loop: raise the recorded maximum (bounded by the racing threads)
        var expected = seen
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.ACQUIRE,
        ](p + 1, expected, now):
            break
        seen = expected


@always_inline
def _run_leave(run_at: Int):
    if run_at == 0:
        return
    _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=run_at), Int64(-1))


def _fit_like(rows: Int, feats: Int, bins: Int, trees: Int, x_at: Int, g_at: Int, use_split: Bool, run_at: Int) -> UInt64:
    var hist = List[Float32](length=feats * bins, fill=Float32(0.0))
    var hist_at = Int(hist.unsafe_ptr())
    var digest = UInt64(1469598103934665603)
    for tree in range(trees):  # driver-loop: over the trees of the fit-shaped loop
        for level in range(_FIT_LEVELS):  # driver-loop: over the levels of one tree
            var scale = Float32(1 + ((tree + level) & 3))

            def column(f: Int) {imm rows, imm bins, imm x_at, imm g_at, imm hist_at, imm scale, imm run_at}:
                _run_enter(run_at)
                var x = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=x_at)
                var g = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=g_at)
                var h = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=hist_at)
                for b in range(bins):  # native data loop (one feature's bins)
                    h[f * bins + b] = Float32(0.0)
                for r in range(rows):  # native data loop (one feature's rows, in row order: the fold)
                    var cell = f * bins + Int(x[f * rows + r])
                    h[cell] = h[cell] + g[r] * scale
                _run_leave(run_at)

            if use_split:
                host_parallelize(column, feats, rows * feats * 2)
            else:
                for f in range(feats):  # driver-loop: the one-thread arm, features in order
                    column(f)
            for i in range(feats * bins):  # driver-loop: the serial read of one level's histograms
                digest = (digest ^ UInt64(bitcast[DType.uint32](hist[i]))) * UInt64(1099511628211)
    _ = len(hist)  # written through `hist_at` by the items
    return digest


def _fit_inputs(rows: Int, feats: Int, bins: Int, mut x: List[UInt8], mut g: List[Float32]):
    x = List[UInt8](length=rows * feats, fill=UInt8(0))
    g = List[Float32](length=rows, fill=Float32(0.0))
    for i in range(rows * feats):  # driver-loop: fixture fill
        x[i] = UInt8(((i * 7919 + 13) // 3) % bins)
    for r in range(rows):  # driver-loop: fixture fill
        g[r] = Float32((r % 97) - 48) * Float32(0.01)


def _fit_shaped(rows: Int, feats: Int, bins: Int, trees: Int) -> Int:
    """One shape, splits on and one thread: same digest (else one failure),
    both times printed."""
    var x = List[UInt8]()
    var g = List[Float32]()
    _fit_inputs(rows, feats, bins, x, g)
    var x_at = Int(x.unsafe_ptr())
    var g_at = Int(g.unsafe_ptr())
    var t0 = perf_counter_ns()
    var one = _fit_like(rows, feats, bins, trees, x_at, g_at, False, 0)
    var t1 = perf_counter_ns()
    var split = _fit_like(rows, feats, bins, trees, x_at, g_at, True, 0)
    var t2 = perf_counter_ns()
    _ = len(x)
    _ = len(g)
    print("host_parallel_check: FIT-SHAPED", rows, "x", feats, "x", trees * _FIT_LEVELS, "levels: one thread",
          Float64(t1 - t0) / 1e6, "ms, splits on", Float64(t2 - t1) / 1e6, "ms (workers",
          host_predict_workers(), ")")
    if one != split:
        print("  fit-shaped", rows, "x", feats, ": digest with splits", hex(split), "!= one thread", hex(one))
        return 1
    return 0


def main() raises:
    var a = Float64(1.0)
    var b = Float64(1.2e308)
    var oracle = a / b
    if _bits(oracle) == UInt64(0):
        abort("host_parallel_check: the calling thread flushes; no oracle")
    var env = host_fp_env()
    comptime N = 16
    var raw = List[Float64](length=N, fill=Float64(-1.0))
    var rp = raw.unsafe_ptr()

    def raw_task(i: Int) {imm rp, imm a, imm b}:
        rp.store(i, a / b)

    sync_parallelize(raw_task, N)
    var separates = False
    for i in range(N):
        if _bits(raw[i]) != _bits(oracle):
            separates = True
    if not separates:
        print("host_parallel_check: VACUOUS: plain sync_parallelize already "
              + "computes in the caller's mode on this platform")
        return
    var bad = 0
    # The GBDT entry keeps the WORKER's environment: its bits are the plain
    # split's, task for task (the recorded GBDT columns; see the module).
    var pool = List[Float64](length=N, fill=Float64(-1.0))
    var pp = pool.unsafe_ptr()

    def pool_task(i: Int) {imm pp, imm a, imm b}:
        pp.store(i, a / b)

    host_parallelize_pool_env(pool_task, N)
    for i in range(N):
        if _bits(pool[i]) != _bits(raw[i]):
            print("  pool entry task", i, "result", pool[i], "!= plain worker", raw[i])
            bad += 1
    for tasks in [1, 2, 3, 7, 16]:
        var got = List[Float64](length=N, fill=Float64(-1.0))
        var envs = List[UInt64](length=N, fill=UInt64(0))
        var gp = got.unsafe_ptr()
        var ep = envs.unsafe_ptr()

        def task(i: Int) {imm gp, imm ep, imm a, imm b}:
            gp.store(i, a / b)
            ep.store(i, host_fp_env())

        host_parallelize(task, tasks)
        for i in range(tasks):
            if _bits(got[i]) != _bits(oracle):
                print("  tasks", tasks, "task", i, "result", got[i], "!= oracle", oracle)
                bad += 1
            if envs[i] & ~UInt64(0x3F) != env & ~UInt64(0x3F):
                # the low six MXCSR bits are sticky exception FLAGS, not modes
                print("  tasks", tasks, "task", i, "env", hex(envs[i]), "!= caller", hex(env))
                bad += 1
    # NESTED REGIONS (lane gbdt-host-par): no region is open outside a split;
    # inside a task one is, the caller's own count becomes one, and a nested
    # item split and a nested pool-env split run every item (on the task's
    # thread) with the bits of their top-level forms.
    comptime OUTER = 4
    comptime INNER = 3
    if host_in_region():
        print("  a region reads open before any split")
        bad += 1
    var seen = List[Int](length=OUTER, fill=0)
    var counts = List[Int](length=OUTER, fill=0)
    var inner = List[Float64](length=OUTER * INNER, fill=Float64(-1.0))
    var inner_pool = List[Float64](length=OUTER * INNER, fill=Float64(-1.0))
    var n_seen = seen.unsafe_ptr()
    var n_counts = counts.unsafe_ptr()
    var n_inner = inner.unsafe_ptr()
    var n_pool = inner_pool.unsafe_ptr()

    def outer(o: Int) {imm n_seen, imm n_counts, imm n_inner, imm n_pool, imm a, imm b}:
        n_seen.store(o, 1 if host_in_region() else 0)
        n_counts.store(o, host_nested_units(16))

        def item(i: Int) {imm n_inner, imm o, imm a, imm b}:
            n_inner.store(o * INNER + i, a / b)

        def pool_item(i: Int) {imm n_pool, imm o, imm a, imm b}:
            n_pool.store(o * INNER + i, a / b)

        host_parallelize_items(item, INNER)
        host_parallelize_pool_env(pool_item, INNER)

    host_parallelize(outer, OUTER)
    if host_in_region():
        print("  a region reads open after the join")
        bad += 1
    if host_nested_units(16) != 16:
        print("  the caller's count is not kept outside a region")
        bad += 1
    # lane host-par: a split takes at most the worker ceiling's threads, so at
    # MOJOLEARN_CPU_THREADS=1 (or on one core) the outer items run on the
    # caller, outside any task, and the region test has nothing to read
    var multi = host_predict_workers() >= 2
    if not multi:
        print("host_parallel_check: NESTED REGIONS VACUOUS: the worker ceiling is 1, every split runs on its caller")
    for o in range(OUTER):
        if multi and (seen[o] != 1 or counts[o] != 1):
            print("  outer task", o, "in_region", seen[o], "nested units", counts[o])
            bad += 1
        for i in range(INNER):
            if _bits(inner[o * INNER + i]) != _bits(oracle):
                print("  nested item", o, i, "result", inner[o * INNER + i], "!= oracle", oracle)
                bad += 1
            if _bits(inner_pool[o * INNER + i]) != _bits(pool[0]):
                print("  nested pool item", o, i, "result", inner_pool[o * INNER + i], "!= pool", pool[0])
                bad += 1
    # CONCURRENT CALLERS (lane leftovers-a, concurrency item 11): two callers
    # that run no host task (the two items of a raw sync_parallelize, standing
    # for two C callers' threads) each reach a host split. Caller 0 opens a
    # split whose two tasks wait for caller 1's answer; caller 1 waits until
    # that split is open, then reads host_in_region and host_nested_units(8)
    # on its own thread. The per-thread mark answers False and 8; the
    # process-wide count of open regions (before) answered True and 1, so
    # caller 1's own top-level split ran serially. Every wait is bounded
    # (5 s): a run whose two callers did not overlap is VACUOUS for this part
    # (said so), never a hang and never a pass.
    var words = List[Int64](length=5, fill=Int64(0))
    # 0: caller 0's split is open; 1: caller 1 answered; 2: caller 1's in_region (1 True);
    # 3: caller 1's nested units; 4: a wait ran out (1)
    var wa = Int(words.unsafe_ptr())

    def caller(c: Int) {imm wa}:
        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=wa)
        if c == 0:

            def wait_task(t: Int) {imm wa}:
                var v = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=wa)
                Atomic.store[ordering=Ordering.RELEASE](v, Int64(1))
                var start = perf_counter_ns()
                while Atomic.load[ordering=Ordering.ACQUIRE](v + 1) == Int64(0):  # driver-loop: bounded wait for caller 1
                    if perf_counter_ns() - start > 5_000_000_000:
                        Atomic.store[ordering=Ordering.RELEASE](v + 4, Int64(1))
                        break
                    _ = external_call["sched_yield", c_int]()

            host_parallelize(wait_task, 2)
            return
        var start = perf_counter_ns()
        while Atomic.load[ordering=Ordering.ACQUIRE](w) == Int64(0):  # driver-loop: bounded wait for caller 0's split
            if perf_counter_ns() - start > 5_000_000_000:
                Atomic.store[ordering=Ordering.RELEASE](w + 4, Int64(1))
                break
            _ = external_call["sched_yield", c_int]()
        Atomic.store[ordering=Ordering.RELEASE](w + 2, Int64(1) if host_in_region() else Int64(0))
        Atomic.store[ordering=Ordering.RELEASE](w + 3, Int64(host_nested_units(8)))
        Atomic.store[ordering=Ordering.RELEASE](w + 1, Int64(1))

    sync_parallelize(caller, 2)
    if words[4] != 0:
        print("host_parallel_check: CONCURRENT CALLERS VACUOUS: the two callers did not overlap on this run")
    elif words[2] != 0 or words[3] != 8:
        print("  concurrent callers: caller 1 in_region", words[2], "nested units", words[3],
              "(another caller's open split made this caller's split serial)")
        bad += 1
    _ = len(words)  # written through `wa` by the callers
    # FIT-SHAPED (lane host-par item 5): the whowhen shape (3000 x 9, 300
    # levels' worth of trees: the grain keeps every split on the caller) and a
    # wider one whose levels clear the grain and split. Same bits both ways.
    bad += _fit_shaped(3000, 9, 64, 50)
    bad += _fit_shaped(60000, 32, 64, 10)
    # SIDE BY SIDE (lane host-par item 3): N callers (the items of a raw
    # sync_parallelize, standing for N C callers' threads) each run the wider
    # fit-shaped loop with splits on. Each digest must be the one-thread
    # digest; the threads running feature items at once must stay within the
    # budget (the worker ceiling, plus the callers a full budget keeps
    # serial: at most workers + N - 1), where N callers each splitting across
    # every core would reach N x workers; and the budget must read 0 after.
    var workers = host_predict_workers()
    comptime SIDE = 4
    if workers < 2 * SIDE:
        print("host_parallel_check: SIDE BY SIDE VACUOUS: worker ceiling", workers, "< 8")
    else:
        var sx = List[UInt8]()
        var sg = List[Float32]()
        _fit_inputs(60000, 32, 64, sx, sg)
        var sx_at = Int(sx.unsafe_ptr())
        var sg_at = Int(sg.unsafe_ptr())
        var want = _fit_like(60000, 32, 64, 10, sx_at, sg_at, False, 0)
        var t0 = perf_counter_ns()
        _ = _fit_like(60000, 32, 64, 10, sx_at, sg_at, True, 0)
        var t1 = perf_counter_ns()
        var digests = List[UInt64](length=SIDE, fill=UInt64(0))
        var run = List[Int64](length=2, fill=Int64(0))
        var d_at = Int(digests.unsafe_ptr())
        var run_at = Int(run.unsafe_ptr())

        def side(c: Int) {imm sx_at, imm sg_at, imm d_at, imm run_at}:
            var d = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=d_at)
            d[c] = _fit_like(60000, 32, 64, 10, sx_at, sg_at, True, run_at)

        sync_parallelize(side, SIDE)
        var t2 = perf_counter_ns()
        print("host_parallel_check: SIDE BY SIDE", SIDE, "callers:", Float64(t2 - t1) / 1e6, "ms wall; one caller",
              Float64(t1 - t0) / 1e6, "ms; most threads on items at once", run[1], "(workers", workers, ")")
        for c in range(SIDE):
            if digests[c] != want:
                print("  side by side caller", c, "digest", hex(digests[c]), "!= one thread", hex(want))
                bad += 1
        if Int(run[1]) > workers + SIDE - 1:
            print("  side by side: ", run[1], "threads ran items at once, budget", workers + SIDE - 1)
            bad += 1
        _ = len(sx)
        _ = len(sg)
        _ = len(digests)
        _ = len(run)
    if host_split_busy() != 0:
        print("  the split budget reads", host_split_busy(), "after every split joined (a claim leaked)")
        bad += 1
    if bad:
        abort("host_parallel_check: FAIL (DEVIATION 5900): " + String(bad)
              + " task(s) did not compute in the caller's environment")
    print("host_parallel_check: PASS (caller env " + hex(env)
          + "; plain workers separate, host_parallelize matches the oracle at 1, 2, 3, 7, 16 tasks,"
          + " host_parallelize_pool_env matches the plain workers)")
