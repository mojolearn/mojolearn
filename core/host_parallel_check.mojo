# SPDX-License-Identifier: Apache-2.0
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
)


def _bits(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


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
    for o in range(OUTER):
        if seen[o] != 1 or counts[o] != 1:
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
    if bad:
        abort("host_parallel_check: FAIL (DEVIATION 5900): " + String(bad)
              + " task(s) did not compute in the caller's environment")
    print("host_parallel_check: PASS (caller env " + hex(env)
          + "; plain workers separate, host_parallelize matches the oracle at 1, 2, 3, 7, 16 tasks,"
          + " host_parallelize_pool_env matches the plain workers)")
