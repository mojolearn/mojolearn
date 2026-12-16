# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The row split of the CPU inference paths (lane/infer-speed-classical,
2026-09-17, DEVIATION 2920).

HOST ONLY. The classical, k-NN and KDE host inference entries
(`core/classical_host_predict.mojo`, `core/knn_host_predict.mojo`,
`kde/host/kde_oracle.mojo`) used to walk every output row on the calling
thread. Each output row of those paths is a function of its own input row
and the fitted state alone: a gemm cell reads row `i` of X and row `j` of
the fitted matrix, a k-NN row reads query `i` against the whole index, a
KDE score reads query `i` against the whole training set. No fold crosses a
row, so rows may run on different threads with every statement of a row
kept in its order, and the bits are the bits of the serial walk. This file
holds the one policy every such path reads, so a thread count is one
sentence in one place:

  MOJOLEARN_CPU_THREADS   when set to a positive integer, the ceiling on
                          the tasks one call splits its rows into; the
                          tooling that pins a box to one core exports it as
                          1 (tools/mac_slot.py, tools/nvidia_serial_guard.py),
                          and that setting makes every path here serial.
  unset or not positive   one task per physical core (`num_physical_cores`),
                          capped by the cgroup CPU quota when the process
                          has one (`_cgroup_cpu_quota`, lane fb-metrics),
                          the byte LM host's default (`training/byte_lm_host.
                          mojo::byte_host_worker_count`).

A task owns a CONTIGUOUS range of rows, `[c * chunk, min((c + 1) * chunk,
rows))`, so `tasks` never exceeds `rows` and a single task runs on the
calling thread without touching the pool. Tasks share nothing they write:
each writes its own rows of the caller's output and reads the inputs only.
No task starts another parallel region, and an owner a task reads through a
pointer is transferred only after the join (the step-33 race class,
`gbdt/train.mojo`).

THIS IS NOT A NUMERIC ROW. It changes which thread computes a row, never
what the row computes, so the kernel matrix does not carry it; the CPU
identity column proves it by reading every cell IDENTICAL at the default
count and at 1.
"""
from std.os import getenv
from std.sys.info import num_physical_cores
from std.os.path import exists
from core.shared_slot import SharedSlot

#: The most tasks one call splits into, whatever the box reports; the byte
#: LM host's `BYTE_HOST_MAX_THREADS` bound, kept so a misread environment
#: cannot ask the pool for a million tasks.
comptime HOST_PREDICT_MAX_TASKS = 1024

#: The environment name, spelled once.
comptime HOST_PREDICT_THREADS_ENV = "MOJOLEARN_CPU_THREADS"


#: THE ONE GRAIN RULE (lane perf-host-grain 2026-11-06; value from the
#: measured dispatch, lane host-par 2026-12-08): the smallest amount of work,
#: in scalar element operations (one load plus one arithmetic step on one
#: element), that one host task is given. Below twice this amount a split
#: cannot give two tasks a worthwhile share and runs on the calling thread;
#: above it a split takes at most `work // HOST_MIN_TASK_WORK` tasks. Every
#: split reads it through `host_grain_cap` (`host_predict_task_count_work`,
#: gbdt `_gbdt_units`, core/host_parallel.mojo `host_split_threads` for a
#: caller that passes its `work`); `core/host_lanes.mojo`'s
#: HOST_ROW_TASK_MIN_WORK reads it from here.
#:
#: DERIVATION. A split pays one dispatch D: coroutine frames, the queue, the
#: wake of parked runtime workers, the join. A split into t tasks of W total
#: work takes about W / t + D instead of W, so it only gains when each task
#: carries more than D: grain = D / (time per operation). The first estimate
#: was D = 5-50 us (2^16 operations at ~1 ns). The orchestrator's measurement
#: (32-core CPU box, the whowhen GradientBoosting repro, core/host_parallel.mojo
#: THE COST OF A SPLIT) put the extra wall per fit at (11.13 - 4.06) / 4 =
#: 1.77 s, the same at a cap of 2, 4 and the default, over 300 trees x 6
#: levels whose multi-task splits under the old grain were the cosine gains at
#: 8 or more leaves, the parent copies at 32 and the noise pass: about 4 to 20
#: per tree, so D was about 0.3 to 1.5 ms per split on that box. The grain is
#: the LOWER end of that range rounded to a power of two: 2^19 operations, about
#: 0.5 ms at ~1 ns each, so every task carries at least one dispatch and a
#: split pays only for work of 1 ms or more (2^20 operations). It is a
#: dispatch cost, not a shape: it applies to every caller, every row count and
#: every feature count alike (a 30000-row fit's histograms or a 1 M-cell
#: predict split exactly when their own work clears it). A box whose dispatch
#: is cheaper loses at most the split of calls under ~1 ms. A/B owed: this
#: value against 2^16 on the repro table and on one large host predict
#: (core/host_parallel_check.mojo FIT-SHAPED).
comptime HOST_MIN_TASK_WORK = 1 << 19


def _host_threads_env() -> Int:
    """MOJOLEARN_CPU_THREADS as a positive integer, or 0 when it is unset,
    empty, not an integer or not positive (each of those means "the
    default"; a misspelled setting is never a silent one-thread run and
    never a refusal, because a thread count moves no bit)."""
    var s = String(getenv(HOST_PREDICT_THREADS_ENV))
    if s == "":
        return 0
    try:
        var v = Int(atol(s))
        if v > 0:
            return v
        return 0
    except:
        return 0


def _read_words(path: String) -> List[String]:
    """The whitespace-separated words of a small text file, or none."""
    var out = List[String]()
    try:
        if not exists(path):
            return out^
        var text: String
        with open(path, "r") as fh:
            text = fh.read()
        for w in text.split():  # driver-loop: the words of a one-line control file
            out.append(String(w))
    except:
        pass
    return out^


def _cgroup_cpu_quota() -> Int:
    """The CPU quota of the process's cgroup in whole cores (rounded up), or
    0 when there is none or it cannot be read: cgroup v2 `cpu.max`
    ("<quota> <period>" or "max <period>"), else cgroup v1
    `cpu.cfs_quota_us` / `cpu.cfs_period_us` (-1: none).
    Lane fb-metrics (2026-11-17): a rented container shows the host's
    cores (the L40S box: 128 physical, 256 visible) while its quota is 28;
    one task per visible physical core on such a box splits a host copy into
    128 tasks under a 28-core quota (resample on a 880 MB output read 6.5x
    slower than 0.8.55's single NumPy gather). AGENTS.md's own rule: the
    core count is the allocation, not the host's visible CPUs.

    fb-audit (2026-11-17): the quota is read along the process's OWN cgroup
    path (/proc/self/cgroup: "0::<path>" for v2, the "cpu" controller line
    for v1) and every ancestor up to the mount root, taking the tightest:
    reading only the mount root saw no quota when there is no cgroup
    namespace (a systemd slice or a runtime that does not namespace), where
    the root has no `cpu.max` and the limit sits on the leaf or a parent.
    Inside a namespaced container the path is "/" and this is the root read
    it was. Runs once per process (`_HostThreadPolicy`)."""
    var best = 0
    try:
        var v2_rel = String("")
        var v1_rel = String("")
        var text = _read_text("/proc/self/cgroup")
        for line in text.split("\n"):  # driver-loop: the lines of a small control file
            var row = String(line)
            var parts = row.split(":")
            if len(parts) < 3:
                continue
            if String(parts[0]) == "0" and String(parts[1]) == "":
                v2_rel = String(parts[2])
                continue
            var controllers = String(parts[1])
            for c in controllers.split(","):  # driver-loop: the controllers of one line
                if String(c) == "cpu":
                    v1_rel = String(parts[2])
        best = _cgroup_tighter(best, _cgroup_walk("/sys/fs/cgroup", v2_rel, True))
        best = _cgroup_tighter(best, _cgroup_walk("/sys/fs/cgroup/cpu", v1_rel, False))
    except:
        pass
    return best


def _read_text(path: String) -> String:
    """A small text file's contents, or "" when it is missing or unreadable."""
    try:
        if not exists(path):
            return String("")
        var text: String
        with open(path, "r") as fh:
            text = fh.read()
        return text^
    except:
        return String("")


def _cgroup_tighter(best: Int, quota: Int) -> Int:
    """The smaller positive quota of the two (0 means none)."""
    if quota > 0 and (best == 0 or quota < best):
        return quota
    return best


def _cgroup_dir_quota(dir: String, v2: Bool) -> Int:
    """Whole cores (rounded up) of one cgroup directory's CPU quota, or 0."""
    try:
        var quota = 0
        var period = 0
        if v2:
            var w = _read_words(dir + "/cpu.max")
            if len(w) < 2 or w[0] == "max":
                return 0
            quota = Int(atol(w[0]))
            period = Int(atol(w[1]))
        else:
            var q = _read_words(dir + "/cpu.cfs_quota_us")
            var p = _read_words(dir + "/cpu.cfs_period_us")
            if len(q) < 1 or len(p) < 1:
                return 0
            quota = Int(atol(q[0]))
            period = Int(atol(p[0]))
        if quota > 0 and period > 0:
            return (quota + period - 1) // period
    except:
        pass
    return 0


def _cgroup_walk(root: String, rel: String, v2: Bool) -> Int:
    """The tightest quota on `root` and each directory of `rel` below it
    (`rel` "" or "/" is the root alone)."""
    var best = _cgroup_tighter(0, _cgroup_dir_quota(root, v2))
    var at = root
    try:
        for part in rel.split("/"):  # driver-loop: the components of one cgroup path
            var name = String(part)
            if name.byte_length() == 0:
                continue
            at = at + "/" + name
            best = _cgroup_tighter(best, _cgroup_dir_quota(at, v2))
    except:
        pass
    return best


def _host_threads_resolve(requested: Int) -> Int:
    """The worker ceiling for a request: the request when positive, else
    one per physical core, capped by the cgroup CPU quota when there is one,
    clamped to [1, HOST_PREDICT_MAX_TASKS]. A thread count moves no bit."""
    var workers = requested
    if workers <= 0:
        workers = num_physical_cores()
        var quota = _cgroup_cpu_quota()
        if quota > 0 and quota < workers:
            workers = quota
    if workers < 1:
        workers = 1
    if workers > HOST_PREDICT_MAX_TASKS:
        workers = HOST_PREDICT_MAX_TASKS
    return workers


struct _HostThreadPolicy(Defaultable, Movable):
    """The thread policy, read ONCE per process (lane perf-host-grain,
    2026-11-06): every split used to read the environment, build a String
    and parse it, and ask the system for the core count. The process-wide
    named global is shared by every host binding loaded in the process, so
    all of them see one value. A change of MOJOLEARN_CPU_THREADS after the
    first split of the process is not seen; set it before importing."""
    var requested: Int
    var workers: Int

    def __init__(out self):
        self.requested = _host_threads_env()
        self.workers = _host_threads_resolve(self.requested)


comptime _HOST_THREAD_POLICY = SharedSlot[_HostThreadPolicy, "MojolearnHostThreadPolicyV2"]


def host_predict_workers() -> Int:
    """The resolved worker ceiling (environment, else physical cores,
    clamped to [1, HOST_PREDICT_MAX_TASKS]). Read once per process."""
    try:
        return _HOST_THREAD_POLICY.get_or_create_ptr()[].workers
    except:
        return _host_threads_resolve(_host_threads_env())


def host_predict_task_count(rows: Int) -> Int:
    """How many contiguous row tasks a call over `rows` output rows splits
    into: the environment's ceiling when it names one, else one per
    physical core, never more than `rows`, never more than
    HOST_PREDICT_MAX_TASKS, at least 1. For a call whose work per row is
    known, `host_predict_task_count_work` also applies the grain floor."""
    if rows <= 1:
        return 1
    var workers = host_predict_workers()
    if workers > rows:
        workers = rows
    return workers


def host_predict_task_count_work(rows: Int, work: Int) -> Int:
    """`host_predict_task_count(rows)` with the grain floor (lane
    perf-host-grain): `work` is the WHOLE call's scalar element operations
    (elements touched, times the inner length for a pairwise or reduction
    item). Below 2 * HOST_MIN_TASK_WORK the call is one task on the calling
    thread; above it, at most `work // HOST_MIN_TASK_WORK` tasks, so every
    task owns at least HOST_MIN_TASK_WORK operations. A `work` of 0 or less
    means unknown and applies no floor.

    ONLY for row-independent splits (every row a function of its own input
    and the fitted state, the contract of this module): the task count then
    moves no bit. A split whose partition feeds an ordered fold keeps its
    own partition and is not given this count."""
    var tasks = host_predict_task_count(rows)
    if tasks <= 1 or work <= 0:
        return tasks
    if work < 2 * HOST_MIN_TASK_WORK:
        return 1
    var cap = work // HOST_MIN_TASK_WORK
    if tasks > cap:
        tasks = cap
    return max(tasks, 1)


def host_grain_cap(tasks: Int, work: Int) -> Int:
    """A caller's row-task count `tasks` with the grain floor applied: 1
    when `work` (the whole call's scalar element operations) is below
    2 * HOST_MIN_TASK_WORK, else at most `work // HOST_MIN_TASK_WORK`;
    `work <= 0` (unknown) leaves `tasks` as given. For row-independent
    splits only, like `host_predict_task_count_work`."""
    if tasks <= 1 or work <= 0:
        return max(tasks, 1)
    if work < 2 * HOST_MIN_TASK_WORK:
        return 1
    return max(1, min(tasks, work // HOST_MIN_TASK_WORK))


@always_inline
def host_predict_chunk(rows: Int, tasks: Int) -> Int:
    """Rows per task, the ceiling of `rows / tasks`; task `c` owns
    `[c * chunk, min((c + 1) * chunk, rows))`."""
    if tasks < 1:
        return rows
    return (rows + tasks - 1) // tasks


#: The pointer every `_into` entry takes: the host bindings' own type
#: (`core/hostptr.mojo::f32_ptr`), so a binding hands the caller's
#: address straight through and a List door rebinds its storage to it.
comptime HostF32Ptr = MutPointer[Float32, MutUntrackedOrigin]
comptime HostF64Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime HostU32Ptr = MutPointer[UInt32, MutUntrackedOrigin]
comptime HostI64Ptr = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def host_list_ptr(x: List[Float32]) -> HostF32Ptr:
    """A List's storage as `HostF32Ptr`, the `rebind` `core/gram_multi_gpu.
    mojo` performs on its shard list. The List must outlive every read
    and write through the result; the callers here keep it in a local
    until after the join."""
    return rebind[HostF32Ptr](x.unsafe_ptr())


@always_inline
def host_list_ptr_u32(x: List[UInt32]) -> HostU32Ptr:
    """`host_list_ptr` for the k-NN index output."""
    return rebind[HostU32Ptr](x.unsafe_ptr())
