# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The part of checks/native_tests/testsuite_cases.mojo that imports nothing of the core (lane parity-link, 2026-12-11).

A check that reaches the product through the Mojo API LINKS the built C library (src/mojo_api/LINKING.md) and must not
compile any core module into itself (two copies of the core's process state in one process); testsuite_cases.mojo
imports core/host_parallel.mojo for its parallel case tables. So the helpers both kinds of check use are written once
here, and testsuite_cases.mojo calls these bodies (no second copy):

- `require(ok, message)`: raise `message` when `ok` is false.
- `check_cases_serial(label, n, body)`: a case table in order on the calling thread; every failing row named in the one
  raised error (`raise_failures`, which testsuite_cases.mojo's parallel tables use too).
- `check_cases_threads(label, n, body, context)` (body: a file-scope `ThreadBody`): the n cases at once, each on its own pthread, for a linked check whose units
  each call the library from their own thread.
- `FIXTURE_ROOT`, `fixture_path(family, name)`, `read_fixture_bytes(path)`: the stored fixtures' directory and bytes.
- `fixture_values[dt](path, count)`: a stored little-endian vector of `count` elements of `dt` (negative: the file's
  length), the extent checked; one copy of the bytes into the list (every column this runs on is little-endian: x86-64
  and Arm64 hosts), so no per-element loop and no thread split.

No `main()` here: a shared helper module, not a test file.
"""
from std.memory import unsafe_memcpy
from std.sys import size_of
from std.ffi import c_int, external_call  # `check_cases_threads` (one pthread per unit; no core module)

# How many failing rows one error message lists (the count is always exact).
comptime _LISTED_FAILURES = 20

# The stored fixtures, relative to the repository root (where the checks run).
comptime FIXTURE_ROOT = "src/checks/native_tests/fixtures"


def require(ok: Bool, message: String) raises:
    """Raise `message` when `ok` is false."""
    if not ok:
        raise Error(message)


def raise_failures(label: String, n: Int, failed: List[Int], messages: List[String], names: List[String]) raises:
    """One error naming every failing row of a case table (at most `_LISTED_FAILURES` listed; the count exact)."""
    var count = 0
    var text = String("")
    for i in range(n):  # driver-loop: over the case slots, after the run
        if failed[i] != 0:
            count += 1
            if count <= _LISTED_FAILURES:
                text += "\n      " + label + " row " + String(i)
                if len(names) > i and names[i].byte_length() > 0:
                    text += " (" + names[i] + ")"
                text += ": " + messages[i]
    if count > 0:
        raise Error(label + ": " + String(count) + " of " + String(n) + " cases failed" + text)


def check_cases_serial[F: def(Int) raises -> None](label: String, n: Int, ref body: F) raises:
    """Run `body(0) ... body(n - 1)` in order on the calling thread (the cases share the one device context and its
    pool, or the Mojo API's one call at a time, so they may not run concurrently); raise one error naming every failing
    row."""
    var failed = List[Int](length=n, fill=0)
    var messages = List[String](length=n, fill=String(""))
    for unit in range(n):  # driver-loop: over the cases, in order on the one device
        try:
            body(unit)
        except problem:
            messages[unit] = String(problem)
            failed[unit] = 1
    raise_failures(label, n, failed, messages, List[String]())


comptime _ThreadMain = def(Int) thin abi("C") -> Int
#: A `check_cases_threads` body: a FILE-SCOPE function of (unit, context), never a closure. Box job cpc1-0003
#: (2026-12-13, the first compile of the pthread form): the thread's entry was generic over the body's closure type,
#: and Mojo 1.2 types every function that is generic over a closure type `capturing`, which does not convert to a
#: thin C entry ("cannot implicitly convert 'def _threads_unit(arg: Int) capturing abi("C") thin -> Int' ..."; 21
#: checks did not compile). A thin function has one type, so the entry is not generic; what a closure captured is
#: passed as `context` (one word: a value, or the address of the caller's words, alive until the call returns).
comptime ThreadBody = def(Int, Int) thin raises -> None
#: a `check_cases_threads` unit's thread stack (lane w52-core): 8 MiB, the Linux main-thread default, on every target
comptime _THREAD_STACK_BYTES = 8 * 1024 * 1024


struct _ThreadsJob(Movable):
    """One unit of `check_cases_threads`: its index, the body's address (a `ThreadBody` value's), the body's context
    word and the two result lists' element addresses."""

    var unit: Int
    var body_at: Int
    var context: Int
    var failed_at: Int
    var messages_at: Int

    def __init__(out self, unit: Int, body_at: Int, context: Int, failed_at: Int, messages_at: Int):
        self.unit = unit
        self.body_at = body_at
        self.context = context
        self.failed_at = failed_at
        self.messages_at = messages_at


def _threads_unit(arg: Int) abi("C") -> Int:
    """A unit's own pthread (`check_cases_threads`): runs the body on its unit and records a failure's words."""
    var job = UnsafePointer[_ThreadsJob, MutAnyOrigin](unsafe_from_address=arg)
    var body = UnsafePointer[ThreadBody, MutAnyOrigin](unsafe_from_address=job[].body_at)[]
    var fp = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=job[].failed_at)
    var mp = UnsafePointer[String, MutAnyOrigin](unsafe_from_address=job[].messages_at)
    var unit = job[].unit
    try:
        body(unit, job[].context)
    except problem:
        mp[unsafe_offset=unit] = String(problem)
        fp.unsafe_store(unit, 1)
    return 0


def check_cases_threads(label: String, n: Int, body: ThreadBody, context: Int = 0) raises:
    """Run `body(0, context) ... body(n - 1, context)` at once, each on its OWN pthread, for a LINKED check (lane w40-heavy-import): the
    thread cases of tests/native/lock_device_threads.mojo and the linked search and meta checks, whose units each own
    their states and call the library's C entries from their own thread (capi/mojolearn_core.h THREADS), as a Rust,
    Go or Julia caller's threads do (checks/native_tests/lock_foreign_threads_check.mojo). testsuite_cases.mojo
    `check_cases` is the core-compiled form: it splits through core/host_parallel.mojo, which a linked program may not
    compile (module note). Raise one error naming every failing row.

    w51-native (job 0105 iterimp_save_check and nested_meta_exports, rc 124: both hung): the units ran as TASKS of the
    runtime's pool (`sync_parallelize`), the pool the library's own host splits use. A unit of a kind without
    MOJOLEARN_GIL_FREE (IterativeImputer, the meta-estimators) holds the process lock across its call; the others
    BLOCK in pthread_mutex_lock on pool workers, and the holder's host split (core/host_parallel.mojo, after the pool
    gate) queues its items on the same pool and waits in the runtime's join: with every worker either parked in that
    join or blocked on the process lock, no worker was left to run the items (core/process_lock.mojo R1: a task never
    waits for the process lock; here the waiters were pool workers). On their own pthreads the units' waits park
    their own threads only, and the library's splits keep the whole pool."""
    var failed = List[Int](length=n, fill=0)
    var messages = List[String](length=n, fill=String(""))
    if n > 0:
        var held: ThreadBody = body
        var body_at = Int(UnsafePointer(to=held))
        var jobs = List[_ThreadsJob](capacity=n)
        for u in range(n):  # driver-loop: the units' jobs, made before any thread starts (the list never moves after)
            jobs.append(_ThreadsJob(u, body_at, context, Int(failed.unsafe_ptr()), Int(messages.unsafe_ptr())))
        var tids = List[Int64](length=n, fill=Int64(0))
        var started = List[Bool](length=n, fill=False)
        var start: _ThreadMain = _threads_unit
        var code = UnsafePointer(to=start).bitcast[Int]()[]
        _ = start
        # lane w52-core audit: each unit's thread gets an explicit stack (_THREAD_STACK_BYTES), as core/verify_run.mojo's
        # loopback peer does: a thread started with no attributes gets the platform default, 512 KiB for a secondary
        # thread on macOS, and a unit fits and predicts whole estimators. The attribute object is opaque (56 bytes on
        # Linux x86_64, 64 on Linux arm64 and macOS): 128 bytes of words hold it on every target; it is destroyed after
        # the creates (pthread_create copies what it needs). Without it (init refused) the default attributes stand.
        var attr = List[Int64](length=16, fill=Int64(0))
        var attr_at = Int(attr.unsafe_ptr())
        var attr_made = external_call["pthread_attr_init", c_int](attr_at) == 0
        if attr_made:
            _ = external_call["pthread_attr_setstacksize", c_int](attr_at, _THREAD_STACK_BYTES)
        for u in range(n):  # driver-loop: one pthread per unit
            var rc = external_call["pthread_create", c_int](Int(tids.unsafe_ptr()) + u * 8,
                                                            attr_at if attr_made else 0, code,
                                                            Int(jobs.unsafe_ptr()) + u * size_of[_ThreadsJob]())
            if rc == 0:
                started[u] = True
            else:
                messages[u] = String("pthread_create failed (rc ") + String(Int(rc)) + ")"
                failed[u] = 1
        if attr_made:
            _ = external_call["pthread_attr_destroy", c_int](attr_at)
        _ = len(attr)  # the attribute words are read by pthread_create
        for u in range(n):  # driver-loop: join the started threads
            if started[u]:
                _ = external_call["pthread_join", c_int](Int(tids[u]), 0)
        _ = len(jobs)  # read by the threads through their addresses until the joins (AGENTS.md part 6)
        _ = len(tids)
        _ = held  # the body's word is read by the threads through `body_at` until the joins
    _ = len(failed)  # (written through the jobs' addresses by the threads until the join: AGENTS.md part 6)
    _ = len(messages)
    raise_failures(label, n, failed, messages, List[String]())


def fixture_path(family: String, name: String) -> String:
    """`checks/native_tests/fixtures/<family>/<name>`."""
    return String(FIXTURE_ROOT) + "/" + family + "/" + name


def read_fixture_bytes(path: String) raises -> List[UInt8]:
    """The bytes of a stored fixture."""
    var f = open(path, "r")
    var bytes = f.read_bytes()
    f.close()
    return bytes^


def fixture_values[dt: DType](path: String, count: Int) raises -> List[Scalar[dt]]:
    """The little-endian elements of `dt` of a stored fixture (paths relative to the repository root). `count` is the
    extent the file must hold; a negative `count` takes it from the file (its length a whole number of elements)."""
    comptime width = size_of[dt]()
    var bytes = read_fixture_bytes(path)
    var n = count
    if n < 0:
        if len(bytes) % width != 0:
            raise Error("fixture extent: " + path + " holds " + String(len(bytes)) + " bytes, not whole "
                        + String(8 * width) + "-bit elements")
        n = len(bytes) // width
    if len(bytes) != width * n:
        raise Error("fixture extent: " + path + " holds " + String(len(bytes)) + " bytes, expected "
                    + String(width * n))
    var values = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
    if n > 0:
        unsafe_memcpy(dest=values.unsafe_ptr().bitcast[UInt8](), src=bytes.unsafe_ptr(), count=width * n)
    _ = len(bytes)  # (read by the copy above: AGENTS.md part 6)
    return values^


def read_f32_file(path: String) raises -> List[Float32]:
    """A stored little-endian float32 vector, its length taken from the file."""
    return fixture_values[DType.float32](path, -1)


def read_i32_file(path: String) raises -> List[Int32]:
    """A stored little-endian int32 vector, its length taken from the file."""
    return fixture_values[DType.int32](path, -1)
