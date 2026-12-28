# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE HOST THREAD SPLIT: `sync_parallelize` with a PINNED floating-point
environment (lane cpu, 2026-09-27, DEVIATION 5900).

EVERY host thread split in the tree goes through this module.
`tools/check_host_parallel_sites.py` (run by `pixi run check-host-parallel`)
refuses any `.mojo` file outside it that calls `sync_parallelize` directly.
This module also absorbs lane/algos-linear's `core/host_fp_env.mojo`
(`host_ieee_fp_enter` / `host_ieee_fp_leave` around each task body, main
0b7b6d5c1): `host_parallelize` below does the same job at the split rather
than inside each body, so that file and its calls in
`core/classical_host_predict.mojo` and `glm/estimator.mojo` were removed
when the two merged, and no second environment module is ever added.

MEASURED, NOT ASSUMED. On an x86 RunPod box (AMD EPYC 7352, the pinned
toolchain) the calling thread's MXCSR reads 0x1fa0 (the IEEE default) and
every worker thread `sync_parallelize` dispatches onto reads 0x9fe0: the
Mojo runtime's workers run with FTZ (bit 15) and DAZ (bit 6) set. A host
path therefore computed a subnormal result as a subnormal when its rows ran
on the calling thread and as a signed zero when they ran on a worker. The
bits depended on the THREAD COUNT and on which rows a task owned:
`LogisticRegression.predict_proba` (float64 `1 / (1 + exp(709.39))` =
8.22e-309) read DIVERGENT CPU against CUDA on the `dupes` fixture at the
default thread count and IDENTICAL at MOJOLEARN_CPU_THREADS=1, and the
GPU binding's serial host link agreed with the one-thread run.

THE MOVE IS PIN. There are exactly two entries:

- `host_parallelize(func, n)`: every task runs in the CALLING thread's
  environment. It reads MXCSR (x86) or FPCR (Arm) on the caller; each task
  installs it, runs the body and restores the worker's own value, so the
  runtime's pool is left as it was found. This is the entry for every host
  loop. The caller's environment is the one a one-task (serial) run uses,
  so a split's bits no longer depend on the task count.
- `host_parallelize_pool_env(func, n)`: the tasks keep the runtime WORKER's
  environment (FTZ+DAZ on x86). Only the GBDT fit's host regions use it
  (`gbdt/train.mojo`, `gbdt/resident_model.mojo`, `gbdt/host/gbdt_oracle.mojo`):
  every recorded GBDT column (CUDA, AMD, Apple and CPU) was computed with
  their border search and staging on pool workers, and pinning the caller's
  environment there moved 74 `denormal`-fixture cells of the gbdt,
  cross-val and saved-model lanes on the CUDA column (measured at 762f811cc).
  Moving GBDT to the caller's environment is a column re-record and is the
  trees lane's call (the GBDT environment question). Its bits do not depend on the task count: a pool task runs
  with FTZ+DAZ even at n = 1. OPEN, named: gbdt_oracle's serial small-fit
  arm (`n_rows * n_features < 2^18`) runs on the calling thread.

Float32 arithmetic spelled through `ftz` (`checks/numerics.mojo`, an integer
test) reads the same under either mode; what the pin fixes is everything
that is not: float64 host arithmetic (the probability links,
`portable_exp64`/`portable_log64`) and any float32 operation whose operand
or result can be subnormal before its flush. A target with neither register
(none today) runs the tasks as `sync_parallelize` does.

CELLS THAT MOVED (DEVIATION 5900; each was thread-count dependent before,
none moved at MOJOLEARN_CPU_THREADS=1): `logistic-unpenalized-no-intercept`
on `dupes` (infer, batch), CPU column only; it now equals the CUDA column.

`host_fp_env` / `host_fp_env_set` are exported for a caller that owns its
own threads.

NESTED REGIONS (lane gbdt-host-par, 2026-11-21). What `sync_parallelize`
does when it is called from inside a task of the same pool, read from the
published sources (`max/algorithm/backend/cpu/parallelize.mojo`, the
runtime's `TaskGroup.wait`), not from a run: with more than one work item
it never runs them inline. It queues every item on the one process pool
and BLOCKS the calling worker in the runtime's wait until they are done.
So an inner split from a pool task parks that worker; when the outer split
holds every worker (one task per core, the member set's plan) no worker is
left to run the inner items unless the runtime's wait helps, which nothing
documents, and a pool that does help still runs outer and inner tasks
interleaved on the same threads. Only one work item runs on the caller.

`host_in_region()` is how a split learns that it runs inside a pool task:
every task of a split of more than one task marks ITS OWN THREAD for the
task's duration (one pthread key shared with the device-work guests,
core/device_work_lock.mojo `device_work_task_enter` / `_leave`; the mark of
a lending split's task is the lent record, else DEVICE_WORK_IN_TASK). A
caller that sizes its own split asks it and takes ONE task when its thread
is marked, which both entries run on the calling thread, in the
environment the outer task already installed (the caller's, the one the
inner tasks would have been pinned to). The mark is never zero inside a
pool task (no deadlock, never more runnable threads than cores). Lane
leftovers-a (concurrency item 11): it was ONE process-wide count of open
regions, so a top-level split on another thread (a second C caller) that
overlapped an open region ran serially on its caller; now each caller's
top-level split may take the pool when no other caller's split holds it
(THE POOL GATE below) (the same bits: a split's task count and
fold order never depended on the mark). A task run by a raw
`sync_parallelize` outside these entries carries no mark, as it carried
no count before. Decided by core/host_parallel_check.mojo CONCURRENT
CALLERS.

THE COST OF A SPLIT (lane host-par, 2026-12-08). Measured by the
orchestrator on the 32-core CPU box (whowhen repro, GradientBoosting
Logloss, 300 SymmetricTree trees of depth 6, 3000 x 9, four fits in a row):
4.06 s wall / 4.22 s CPU at MOJOLEARN_CPU_THREADS=1, 11.13 s / 29.02 s at 2,
10.86 s / 29.00 s at 4, 10.87 s / 29.61 s unset. The extra cost did not fall
with the thread cap, so it is per SPLIT, not per item: each `sync_parallelize`
of more than one item heap-allocates one coroutine frame per item, queues
them on the runtime's process pool, wakes parked workers (which then spin for
work before they park again: the CPU column) and blocks the caller on the
join. Our wrapper added only constant work per split (a slot read, one
getspecific, the MXCSR pair and a mark per task), and the pool is already one
per process. What made the fit 2.7x slower was HOW OFTEN it paid that: the
grain floor assumed a dispatch of 5-50 us (HOST_MIN_TASK_WORK 2^16), so the
level-sized splits of a small fit (the cosine gains, the parent copies)
still split, a few per tree, 300 trees per fit. Removed: (1) the per-item
task: a split now launches one task per claimed thread, and the tasks take
items from one counter on the caller's stack, so a split of 1000 columns no
longer allocates and queues 1000 coroutines; (2) the splits that cannot pay
for their dispatch: the grain now comes from the measured dispatch
(core/host_predict_threads.mojo HOST_MIN_TASK_WORK), and a caller that knows
its work passes it (`work`); (3) splits wider than the worker ceiling:
MOJOLEARN_CPU_THREADS caps EVERY split here, including the callers that
passed a raw item count (the GBDT grid's per-feature split, the per-column
splits), so MOJOLEARN_CPU_THREADS=1 now means no task ever reaches the pool.

THE POOL GATE (fits side by side; lane fix-locks audit, 2026-12-10, was
THE BUDGET of lane host-par). ONE outside caller's split is on the runtime's
pool at a time. MEASURED on the CPU box (split CPU library at 4ae9bdc9ee,
rust/mojolearn/tests/abi10.rs, four outside threads each fitting KMeans or
StandardScaler ten times): when the budget was SHARED (each caller's split
took the threads still free) several outside threads were inside
`sync_parallelize` at once and the process hung, 3 runs of 3, every thread
asleep on a futex at 0% CPU; at MOJOLEARN_CPU_THREADS=1 (no split reaches
the pool) 3 of 3 passed. A split now takes the pool with one
compare-exchange on one process-wide word (core/device_work_lock.mojo
`device_work_split_claim`, the word in the named slot every unit image of
the split library shares): 0 -> its thread count, given back after its
join. A split that finds the word held never waits: it runs its items one
after another IN ITS OWN THREAD (the form a one-thread split, a nested
region and MOJOLEARN_CPU_THREADS=1 already use), so N outside threads keep
N cores busy, one of them with the pool's workers too. Cost: that one
compare-exchange per split, nothing per item. Bits: a split's items each run
once, whole, in the environment its entry pins (the caller's for
`host_parallelize`; the pool's flush-to-zero scope for
`host_parallelize_pool_env`, whose serial arm is `sync_parallelize`'s
one-item arm on the caller), so the pooled and the in-thread form give the
same bits. The question for Modular (is concurrent entry from several OS
threads supported): ~/mojolearn-evidence/briefs-20261210/modular-ask-sync_parallelize.md.

A SPLIT INSIDE ANOTHER LIBRARY'S POOL TASK (whowhen symptom 3: fits called
from tasks of `max.algorithm.sync_parallelize` in another Mojo library of
the same process stalled for minutes). Every Mojo library of one process
shares the async runtime's one pool (the runtime's globals are per process),
so a split from such a task queues on that pool and blocks that worker in
the join. Read, not established by a run: (a) the runtime offers no call
that tells a thread "you are a pool worker" (`max.runtime.asyncrt` publishes
`parallelism_level` and `task_id_for_device` only; our tree has no other
runtime import: `sync_parallelize` here is the only pool entry in core,
gbdt and capi), and the pthread name of a runtime worker is not documented,
so a FOREIGN task cannot be told from a C caller's own thread; our own tasks
carry the mark and stay inline. (b) What this lane changed for that case:
every split is capped by MOJOLEARN_CPU_THREADS (before, the raw-count
splits of the GBDT grid and the category maps still queued 9+ tasks at
MOJOLEARN_CPU_THREADS=1, which is why that setting did not help), the grain
keeps a small fit off the pool altogether, and a task that the pool starts
after the caller drained the item counter returns at once, so the caller's
join waits only for the queued tasks to be STARTED, never for their items.
(c) Not fixed: with the default thread setting, a large split from a foreign
task whose pool has no free worker still waits for one in the runtime's
join. The ask for Modular: a public "am I on a runtime worker" query (or a
join that runs queued tasks of its own group inline).
"""
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget
from std.memory import stack_allocation
from std.atomic import Atomic


from max.algorithm import sync_parallelize

from core.launch_log import activity_host_split
from core.device_work_lock import (
    device_work_words, device_work_lend_at, device_work_lend_end, device_work_task_key, device_work_task_mark,
    device_work_task_enter, device_work_task_leave, DEVICE_WORK_IN_TASK, device_work_split_claim,
    device_work_split_release, device_work_split_busy,
)
from core.host_predict_threads import host_predict_workers, host_grain_cap


# lane leftovers-a: the process-wide open-region word (`_host_regions_word`, `_region_open`, `_host_region_step`) is
# gone: each task marks its own thread (module note, NESTED REGIONS)


def host_in_region() -> Bool:
    """True on a thread that is running a task of a host split (module note,
    NESTED REGIONS); False on any other thread, whatever other threads'
    splits are open. A caller that sizes its own split takes one task when
    it is True. One slot read and one getspecific per call: ask once per
    split, never per row."""
    return device_work_task_mark(device_work_words()) != 0


def host_split_busy() -> Int:
    """The threads of the one host split that holds the pool right now (THE
    POOL GATE); 0 once every split joined. For the checks."""
    return device_work_split_busy(device_work_words())


@always_inline
def host_fp_env() -> UInt64:
    """The calling thread's floating-point control word: MXCSR on x86,
    FPCR on Arm, 0 elsewhere."""
    comptime if CompilationTarget.is_x86():
        var p = stack_allocation[1, UInt32]()
        p.unsafe_store(0, UInt32(0))
        llvm_intrinsic["llvm.x86.sse.stmxcsr", NoneType](p)
        return UInt64(p.unsafe_load(0))
    elif CompilationTarget.has_neon():
        return UInt64(llvm_intrinsic["llvm.aarch64.get.fpcr", Int64]())
    else:
        return UInt64(0)


@always_inline
def host_fp_env_set(v: UInt64):
    """Install a control word `host_fp_env` read (no-op elsewhere). The
    write is an intrinsic with side effects on memory, so the task's loads
    and the arithmetic that reads them stay after it."""
    comptime if CompilationTarget.is_x86():
        var p = stack_allocation[1, UInt32]()
        p.unsafe_store(0, UInt32(v))
        llvm_intrinsic["llvm.x86.sse.ldmxcsr", NoneType](p)
    elif CompilationTarget.has_neon():
        llvm_intrinsic["llvm.aarch64.set.fpcr", NoneType](Int64(v))


def host_split_threads(n: Int, work: Int, ceiling: Int) -> Int:
    """The threads a split of `n` independent items wants (the caller
    included) before the budget: at most the host's worker `ceiling`
    (`host_predict_workers`: MOJOLEARN_CPU_THREADS, else the physical cores
    under the cgroup quota; read once by the split), at most `n`, and, when the caller states the
    split's whole `work` in scalar element operations, the ONE GRAIN RULE
    (`host_grain_cap`, core/host_predict_threads.mojo HOST_MIN_TASK_WORK):
    one thread below twice the grain, else at most `work // grain`. A `work`
    of 0 or less is unknown and applies no grain (the caller sized its own
    items, as every caller of `_gbdt_units` and `host_predict_task_count_work`
    does through the same rule). The thread count moves no bit: every item
    runs exactly once, whole, in the caller's environment."""
    var t = min(n, ceiling)
    if work > 0:
        t = host_grain_cap(t, work)
    return max(t, 1)


def host_parallelize[FuncType: def(Int) -> None](ref func: FuncType, n: Int, work: Int = 0):
    """Run `func(0) ... func(n - 1)`, independent items, across the host's
    cores, every item in the caller's floating-point environment (DEVIATION
    5900). `work` (optional) is the whole split's scalar element operations,
    for the grain rule (`host_split_threads`).

    THE SPLIT (lane host-par, 2026-12-08). The items are no longer one pool
    task each: the split takes the pool for `t` threads (its caller
    included, at most the worker ceiling) when no other outside caller's
    split holds it (module note, THE POOL GATE; else every item runs on the
    calling thread), launches `t` tasks, and
    each task takes the next unclaimed item from one counter on the caller's
    stack until none is left. So the pool sees at most `t` tasks (one
    coroutine each, not one per item), a slow item does not hold an idle
    core (the items balance as the pool's own queue balanced them), and an
    item counter that is exhausted lets a task that the pool starts late
    return at once. When the gate, the grain or the ceiling gives one
    thread, every item runs on the calling thread in order, without the
    pool. Every item still runs once, whole and in the same environment, so
    a split's bits do not depend on `t`, on which thread ran an item, or on
    the gate (they never depended on the task count: module note)."""
    if n <= 0:
        return
    # lane fx-verify-trace: the activity record of a verification call counts
    # this split (one slot read and one Bool test when no verification asked;
    # a split is never inside a loop over rows or elements, it IS that loop)
    activity_host_split(n)
    if n == 1:
        func(0)
        return
    # THE NESTED RULE, FOR EVERY CALLER (orchestrator, 2026-11-25): while a
    # region is open the tasks run one after another on the calling thread,
    # which is already in the environment they would be pinned to. An inner
    # split queued on the same pool parks its worker (module note, NESTED
    # REGIONS), and the member route now runs fits of every family inside
    # pool tasks, so the rule cannot be left to each family's own sizing.
    # One slot read (the device-work table, shared with the lend below) and
    # one getspecific per split, never per row. The test reads THIS thread's
    # mark only (lane leftovers-a: was a process-wide count, so another
    # caller's open split made this one serial).
    var words = device_work_words()
    if device_work_task_mark(words) != 0:
        for i in range(n):  # driver-loop: over the tasks of one nested split
            func(i)
        return
    var key = device_work_task_key(words)
    if key < 0:
        # no table or no key (never expected): no task could carry its mark,
        # so a nested split inside it could not see it; the tasks run on the
        # calling thread
        for i in range(n):  # driver-loop: over the tasks of a split whose tasks cannot be marked
            func(i)
        return
    # THE GRAIN, THE CEILING AND THE POOL GATE (lane host-par; gate: lane
    # fix-locks audit): the threads this split may occupy, or 1 when another
    # outside caller's split holds the pool (module note, THE POOL GATE). One
    # compare-exchange per split.
    var ceiling = host_predict_workers()  # one named-slot read per split, shared by the grain and the budget
    var threads = device_work_split_claim(words, host_split_threads(n, work, ceiling), ceiling)
    if threads <= 1:
        # the caller's own environment is the one every task is pinned to
        for i in range(n):  # driver-loop: over the items of a split the grain or the pool gate keeps on its caller
            func(i)
        return
    var env = host_fp_env()
    # THE DEVICE-WORK LOCK (core/device_work_lock.mojo HOST WORKERS): a caller
    # that holds a device's lock lends it to the split, so the tasks' device
    # work runs one at a time under it instead of waiting on the caller (which
    # waits on them). A split with no lock held anywhere pays one load and
    # this one branch. Each task marks its thread: the lent record (a guest of
    # the lock) or DEVICE_WORK_IN_TASK (NESTED REGIONS).
    var lent = device_work_lend_at(words)
    var mark = lent if lent != 0 else DEVICE_WORK_IN_TASK
    # the next unclaimed item: one word on the caller's stack, alive until
    # after the join (no allocation per split)
    var next_item = stack_allocation[1, Int64]()
    next_item.unsafe_store(0, Int64(0))
    var next_at = Int(next_item)

    def task(unit: Int) {imm func, imm env, imm key, imm mark, imm next_at, imm n}:
        var saved = host_fp_env()
        host_fp_env_set(env)
        var had = device_work_task_enter(key, mark)
        var counter = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=next_at)
        while True:  # driver-loop: over the items this task claims
            var i = Int(Atomic[Int64].fetch_add(counter, Int64(1)))
            if i >= n:
                break
            func(i)
        device_work_task_leave(key, had)
        host_fp_env_set(saved)

    sync_parallelize(task, threads)
    _ = next_item.unsafe_load(0)  # the counter is read by the tasks until the join
    device_work_lend_end(lent)
    device_work_split_release(words, threads)


def host_nested_units(units: Int) -> Int:
    """The task count a caller's own rule gave, under the nested rule
    (module note, NESTED REGIONS): one while a region is open, else `units`
    (at least one). For a split whose tasks each take a share of a range, so
    one task takes all of it."""
    if host_in_region():
        return 1
    return max(units, 1)


def host_parallelize_items[FuncType: def(Int) -> None](ref func: FuncType, n: Int, work: Int = 0):
    """`host_parallelize(func, n, work)` for a split whose item count is
    its natural unit (one column, one permutation per item); the items share
    the split's threads (`host_parallelize`, THE SPLIT), and while a region
    is open they run one after another on the calling thread (module note,
    NESTED REGIONS)."""
    # `host_parallelize` applies the nested rule itself (2026-11-25); this name
    # stays for the callers that state "one item per unit".
    host_parallelize(func, n, work)


def host_parallelize_pool_env[FuncType: def(Int) -> None](ref func: FuncType, n: Int, work: Int = 0):
    """`host_parallelize`'s split (the grain, the ceiling, the budget, one
    task per claimed thread taking items from one counter) with the runtime
    WORKER's environment (FTZ+DAZ on x86), for the GBDT fit's host regions
    only; see the module note. Every other host loop uses `host_parallelize`.
    Whatever runs on the calling thread (one item, a nested split, a split
    the grain or the budget keeps serial) runs through `sync_parallelize`'s
    one-item arm, which runs it on the caller with the pool's flush-to-zero
    scope: the bits of a pool task, whatever the thread count."""
    if n <= 0:
        return
    activity_host_split(n)
    if n == 1:
        # one work item runs on the caller with the pool's flush-to-zero
        # scope (sync_parallelize's own one-item arm)
        sync_parallelize(func, 1)
        return
    var words = device_work_words()
    var key = device_work_task_key(words) if device_work_task_mark(words) == 0 else -1
    # NESTED REGIONS (this thread runs a pool task, or, never expected, no task
    # could carry its mark): one thread; else the grain, the ceiling and the
    # budget (`host_parallelize`, THE SPLIT)
    var threads = 1
    if key >= 0:
        var ceiling = host_predict_workers()
        threads = device_work_split_claim(words, host_split_threads(n, work, ceiling), ceiling)
    # the next unclaimed item, one word on the caller's stack (no allocation
    # per split), alive until after the join
    var next_item = stack_allocation[1, Int64]()
    next_item.unsafe_store(0, Int64(0))
    var next_at = Int(next_item)
    if threads <= 1:
        # every item on the calling thread, in order, inside ONE one-item arm
        # (one flush-to-zero scope for the whole run, no launch on the pool)

        def serial(unit: Int) {imm func, imm n}:
            for i in range(n):  # driver-loop: over the items of a split kept on its caller
                func(i)

        sync_parallelize(serial, 1)
        return
    # the device-work lend and the task mark, as `host_parallelize` (core/device_work_lock.mojo HOST WORKERS)
    var lent = device_work_lend_at(words)
    var mark = lent if lent != 0 else DEVICE_WORK_IN_TASK

    def marked_items(unit: Int) {imm func, imm key, imm mark, imm next_at, imm n}:
        var had = device_work_task_enter(key, mark)
        var counter = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=next_at)
        while True:  # driver-loop: over the items this task claims
            var i = Int(Atomic[Int64].fetch_add(counter, Int64(1)))
            if i >= n:
                break
            func(i)
        device_work_task_leave(key, had)

    sync_parallelize(marked_items, threads)
    _ = next_item.unsafe_load(0)  # the counter is read by the tasks until the join
    device_work_lend_end(lent)
    device_work_split_release(words, threads)


comptime HOST_NARROW_CHUNK = 65536


def host_narrow_codes_i32(src_address: Int, dst_address: Int, count: Int):
    """Narrow `count` int64 class codes at `src_address` into int32 at
    `dst_address`, split across the host pool in chunks of
    `HOST_NARROW_CHUNK` words (lane fx-audit, audit-neural finding 1: the
    member predicts' serial narrowing loop). A count of one chunk or less runs
    on the calling thread (`host_parallelize` with one task), so a small
    predict pays no pool launch; the chunk size is a memory-bandwidth grain,
    not a shape rule. Codes are class indices, so the narrowing is exact."""
    var units = (count + HOST_NARROW_CHUNK - 1) // HOST_NARROW_CHUNK

    def task(unit: Int) {imm src_address, imm dst_address, imm count}:
        var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src_address)
        var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst_address)
        var stop = min(count, (unit + 1) * HOST_NARROW_CHUNK)
        for i in range(unit * HOST_NARROW_CHUNK, stop):  # native data loop (one host-pool chunk of codes, not a driver loop)
            dst[unsafe_offset=i] = Int32(src[unsafe_offset=i])

    host_parallelize(task, units)


def host_widen_index_i64(src_address: Int, dst_address: Int, count: Int):
    """Widen `count` int32 row numbers at `src_address` into int64 at
    `dst_address`, split across the host pool in chunks of
    `HOST_NARROW_CHUNK` words, as `host_narrow_codes_i32` (lane fx-audit 10:
    a meta-estimator's int32 draws handed to a member that reads int64 row
    numbers). Exact."""
    var units = (count + HOST_NARROW_CHUNK - 1) // HOST_NARROW_CHUNK

    def task(unit: Int) {imm src_address, imm dst_address, imm count}:
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src_address)
        var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_address)
        var stop = min(count, (unit + 1) * HOST_NARROW_CHUNK)
        for i in range(unit * HOST_NARROW_CHUNK, stop):  # native data loop (one host-pool chunk of row numbers, not a driver loop)
            dst[unsafe_offset=i] = Int64(src[unsafe_offset=i])

    host_parallelize(task, units)
