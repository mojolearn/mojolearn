# SPDX-License-Identifier: Apache-2.0
"""The part of checks/native_tests/testsuite_cases.mojo that imports nothing of the core (lane parity-link, 2026-12-11).

A check that reaches the product through the Mojo API LINKS the built C library (src/mojo_api/LINKING.md) and must not
compile any core module into itself (two copies of the core's process state in one process); testsuite_cases.mojo
imports core/host_parallel.mojo for its parallel case tables. So the helpers both kinds of check use are written once
here, and testsuite_cases.mojo calls these bodies (no second copy):

- `require(ok, message)`: raise `message` when `ok` is false.
- `check_cases_serial(label, n, body)`: a case table in order on the calling thread; every failing row named in the one
  raised error (`raise_failures`, which testsuite_cases.mojo's parallel tables use too).
- `check_cases_threads(label, n, body)`: the n cases at once on the runtime's pool, for a linked check whose units each
  call the library from their own thread.
- `FIXTURE_ROOT`, `fixture_path(family, name)`, `read_fixture_bytes(path)`: the stored fixtures' directory and bytes.
- `fixture_values[dt](path, count)`: a stored little-endian vector of `count` elements of `dt` (negative: the file's
  length), the extent checked; one copy of the bytes into the list (every column this runs on is little-endian: x86-64
  and Arm64 hosts), so no per-element loop and no thread split.

No `main()` here: a shared helper module, not a test file.
"""
from std.memory import unsafe_memcpy
from std.sys import size_of
from max.algorithm import sync_parallelize  # `check_cases_threads` (the runtime's pool; no core module)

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


def check_cases_threads[F: def(Int) raises -> None](label: String, n: Int, ref body: F) raises:
    """Run `body(0) ... body(n - 1)` at once on `n` threads of the runtime's pool (`max.algorithm.sync_parallelize`),
    for a LINKED check (lane w40-heavy-import): the thread cases of tests/native/lock_device_threads.mojo and the
    linked search checks, whose units each own their states and call the library's C entries from their own thread
    (capi/mojolearn_core.h THREADS). testsuite_cases.mojo `check_cases` is the core-compiled form: it splits through
    core/host_parallel.mojo, which a linked program may not compile (module note). Raise one error naming every failing
    row."""
    var failed = List[Int](length=n, fill=0)
    var messages = List[String](length=n, fill=String(""))
    var fp = failed.unsafe_ptr()
    var mp = messages.unsafe_ptr()

    def task(unit: Int) {imm fp, imm mp, imm body}:
        try:
            body(unit)
        except problem:
            mp[unsafe_offset=unit] = String(problem)
            fp.unsafe_store(unit, 1)

    if n > 0:
        sync_parallelize(task, n)
    _ = len(failed)  # (written through `fp` / `mp` by the tasks until the join: AGENTS.md part 6)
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
