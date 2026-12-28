# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TEXT VALUES READ ACROSS THE CORES (lane caps2-core, 2026-12-10).

A TEXT array (capi MOJOLEARN_DTYPE_TEXT, given [values, bytes]) is `count` NUL-ended UTF-8 values back to back in
`nbytes` bytes. These three readers serve a variable-width gather (resample's text column: the old door's object
column, e8b04101e1^ bindings/resample_pandas_pyapi_door.mojo, whose cells it moved by reference):

  text_extent         the bytes of values given without their byte count (rank 1 [values]; serial by nature)
  text_longest_value  the longest value's bytes with its NUL (a gather's output then holds its rows x this)
  text_value_starts   each value's first byte (count + 1 offsets, the last the end of the last value)
  text_gather         the values of rows idx[0 .. m) one after another, in that order (the resampled order)

Each splits its bytes (or its drawn rows) into tasks across the host's cores (`host_parallelize`, the grain of
`host_predict_task_count_work`): one pass per reader, then a prefix over the tasks' few words, then (starts, gather)
a second pass that writes each task's own slots. Once per call that gives a TEXT array; nothing here runs for any
other dtype. State: none.
"""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk, HOST_MIN_TASK_WORK

comptime _TV_U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _TV_IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _TV_I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _TV_WIDTH = 32  # the bytes one vector compare takes (at most 255: their count is summed in a byte)


def _tv_tasks(units: Int, work: Int) -> Int:
    """The task count for `units` independent units of `work` scalar operations in all (at least one)."""
    return max(host_predict_task_count_work(units, work), 1)


def text_extent(address: Int, count: Int) -> Int:
    """The bytes of `count` NUL-ended values at `address` given without their byte count (a TEXT array of rank 1,
    [values]): up to and with its count-th NUL. Serial by nature: where the bytes end is what is being found, so no
    task can be given a range before it is known (a TEXT array given [values, bytes] never comes here). Once per such
    array per call."""
    if address == 0 or count <= 0:
        return 0
    var source = _TV_U8P(unsafe_from_address=address)
    var seen = 0
    var b = 0
    while seen < count:  # the bytes up to the count-th NUL (the extent being found)
        if source[unsafe_offset=b] == 0:
            seen += 1
        b += 1
    return b


def text_longest_value(address: Int, nbytes: Int) -> Int:
    """The longest value of the TEXT bytes at `address` (`nbytes` of them), in bytes with its NUL; trailing bytes
    after the last NUL count as one more value (an upper bound, never short). 0 for no bytes. Each task finds its
    bytes' run before its first NUL, its longest run between two NULs and its run after its last NUL; the tasks' runs
    are then joined in order (a running carry over the tasks' four words)."""
    if address == 0 or nbytes <= 0:
        return 0
    var tasks = _tv_tasks(nbytes, nbytes)
    var chunk = host_predict_chunk(nbytes, tasks)
    var parts = List[Int](length=4 * tasks, fill=0)  # per task: lead, inner, tail, a NUL seen (0 / 1)
    var pp = _TV_IntP(unsafe_from_address=Int(parts.unsafe_ptr()))
    var source = _TV_U8P(unsafe_from_address=address)

    def runs(task: Int) {imm chunk, imm nbytes, imm source, imm pp}:
        var lead = 0
        var inner = 0
        var run = 0
        var seen = False
        for b in range(task * chunk, min((task + 1) * chunk, nbytes)):  # this task's bytes: one compare a byte
            run += 1
            if source[unsafe_offset=b] == 0:
                if seen:
                    inner = max(inner, run)
                else:
                    lead = run
                    seen = True
                run = 0
        pp[unsafe_offset=4 * task] = lead
        pp[unsafe_offset=4 * task + 1] = inner
        pp[unsafe_offset=4 * task + 2] = run
        pp[unsafe_offset=4 * task + 3] = 1 if seen else 0

    host_parallelize(runs, tasks)
    var best = 0
    var carry = 0
    for t in range(tasks):  # small-loop(the tasks' four words: one per core at most)
        if parts[4 * t + 3] != 0:
            best = max(best, max(carry + parts[4 * t], parts[4 * t + 1]))
            carry = parts[4 * t + 2]
        else:
            carry += parts[4 * t + 2]
    return max(best, carry)


@always_inline
def _nuls_between(source: _TV_U8P, first: Int, last: Int) -> Int:
    """The NUL bytes among bytes [first, last): `_TV_WIDTH` bytes a compare, then the rest one by one."""
    var zeros = SIMD[DType.uint8, _TV_WIDTH](0)
    var c = 0
    var b = first
    while b + _TV_WIDTH <= last:  # these bytes: one vector compare each `_TV_WIDTH`
        c += Int(source.unsafe_load[width=_TV_WIDTH](b).eq(zeros).cast[DType.uint8]().reduce_add())
        b += _TV_WIDTH
    while b < last:  # the last bytes, fewer than `_TV_WIDTH`
        if source[unsafe_offset=b] == 0:
            c += 1
        b += 1
    return c


def _tv_nul_counts(address: Int, nbytes: Int, tasks: Int, chunk: Int) -> List[Int]:
    """The NUL bytes in each task's `chunk` of the `nbytes` bytes at `address`: one read across the cores."""
    var counts = List[Int](length=tasks, fill=0)
    var cp = _TV_IntP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var source = _TV_U8P(unsafe_from_address=address)

    def nuls(task: Int) {imm chunk, imm nbytes, imm source, imm cp}:
        cp[unsafe_offset=task] = _nuls_between(source, task * chunk, min((task + 1) * chunk, nbytes))  # this task's bytes

    host_parallelize(nuls, tasks)
    return counts^


def text_values_hold(what: String, address: Int, nbytes: Int, count: Int) raises:
    """THE TEXT COUNT RULE (lane w712): the `nbytes` bytes at `address` hold exactly `count` NUL-ended values, the last
    byte the last value's NUL; else refused in words naming `what`. A text holding a NUL character would be read as two
    values, so its caller's count and its bytes disagree. It was one check in each of six languages' adapters, in six
    wordings. One read of the bytes, once per described TEXT array per call; nothing written. One compare on the length
    keeps a short array's read on the calling thread, with no task and no allocation (lane w712a); a long one is read
    across the cores."""
    if nbytes < 0 or count < 0 or (address == 0 and nbytes > 0):
        raise Error("ValueError: " + what + ": texts described with " + String(count) + " values, " + String(nbytes)
                    + " bytes and " + ("no" if address == 0 else "an") + " address")
    var total = 0
    if nbytes < 2 * HOST_MIN_TASK_WORK:  # (`host_predict_task_count_work`'s floor: under it a split is one task)
        total = _nuls_between(_TV_U8P(unsafe_from_address=address), 0, nbytes) if nbytes > 0 else 0
    else:
        var tasks = _tv_tasks(nbytes, nbytes)
        var counts = _tv_nul_counts(address, nbytes, tasks, host_predict_chunk(nbytes, tasks))
        for t in range(tasks):  # small-loop(the tasks' counts: one per core at most)
            total += counts[t]
    if total == count and (nbytes == 0 or _TV_U8P(unsafe_from_address=address)[unsafe_offset=nbytes - 1] == 0):
        return
    if total > count:
        raise Error("ValueError: " + what + ": a text holds a NUL character, which ends a text (" + String(count)
                    + " texts were given and their bytes hold " + String(total) + ")")
    raise Error("ValueError: " + what + ": " + String(count) + " texts were given, but their " + String(nbytes)
                + " bytes hold " + String(total) + " NUL-ended texts")


def text_value_starts(name: String, address: Int, nbytes: Int, count: Int) raises -> List[Int]:
    """The first byte of each of the `count` values of the TEXT bytes at `address` (`nbytes` of them), and at
    [count] the byte after the last value's NUL. Refused in words when the bytes do not hold exactly `count` NULs (the
    rule every TEXT reader keeps). Two passes across the cores: each task counts its NULs, a prefix over the tasks
    gives each task its first value number, then each task writes the starts of the values its NULs end."""
    var starts = List[Int](length=count + 1, fill=0)
    if count <= 0:
        return starts^
    if address == 0 or nbytes <= 0:
        raise Error("ValueError: mojolearn: " + name + " is a TEXT array of " + String(count) + " values given with "
                    + String(nbytes) + " bytes; a TEXT array is given as [values, bytes]: its values NUL-ended back to "
                    + "back and the byte count as its second extent")
    var tasks = _tv_tasks(nbytes, nbytes)
    var chunk = host_predict_chunk(nbytes, tasks)
    var firsts = _tv_nul_counts(address, nbytes, tasks, chunk)
    var fp = _TV_IntP(unsafe_from_address=Int(firsts.unsafe_ptr()))
    var source = _TV_U8P(unsafe_from_address=address)
    var total = 0
    for t in range(tasks):  # small-loop(the tasks' counts: one per core at most)
        var c = firsts[t]
        firsts[t] = total
        total += c
    if total != count:
        raise Error("ValueError: mojolearn: " + name + " is a TEXT array of " + String(count) + " values, but its "
                    + String(nbytes) + " bytes hold " + String(total) + " NUL-ended values")
    var sp = _TV_IntP(unsafe_from_address=Int(starts.unsafe_ptr()))

    def marks(task: Int) {imm chunk, imm nbytes, imm source, imm fp, imm sp}:
        var k = fp[unsafe_offset=task]  # the values ended before this task's bytes
        for b in range(task * chunk, min((task + 1) * chunk, nbytes)):  # this task's bytes: one compare a byte
            if source[unsafe_offset=b] == 0:
                k += 1
                sp[unsafe_offset=k] = b + 1

    host_parallelize(marks, tasks)
    _ = len(firsts)  # read through `fp` above
    return starts^


def text_gather(name: String, address: Int, starts: List[Int], rows: Int, idx: Int, m: Int, dst: Int,
                capacity: Int) raises -> Int:
    """The values of rows idx[0 .. m) (int32 row numbers below `rows`) of the TEXT bytes at `address` whose value
    starts are `starts` (`text_value_starts`), written one after another into `dst` (`capacity` bytes): the bytes
    written. Two passes across the cores over the drawn rows: each task sums its values' bytes, a prefix over the
    tasks gives each task its first byte, then each task copies its values (one copy a value). Refused in words when
    the values need more than `capacity` bytes (the caller sized it from the longest value)."""
    if m <= 0:
        return 0
    var tasks = _tv_tasks(m, m + starts[rows])
    var chunk = host_predict_chunk(m, tasks)
    var firsts = List[Int](length=tasks, fill=0)
    var fp = _TV_IntP(unsafe_from_address=Int(firsts.unsafe_ptr()))
    var sp = _TV_IntP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var ip = _TV_I32P(unsafe_from_address=idx)

    def lengths(task: Int) {imm chunk, imm m, imm ip, imm sp, imm fp}:
        var s = 0
        for i in range(task * chunk, min((task + 1) * chunk, m)):  # this task's drawn rows: one subtraction a row
            var r = Int(ip[unsafe_offset=i])
            s += sp[unsafe_offset=r + 1] - sp[unsafe_offset=r]
        fp[unsafe_offset=task] = s

    host_parallelize(lengths, tasks)
    var total = 0
    for t in range(tasks):  # small-loop(the tasks' byte counts: one per core at most)
        var s = firsts[t]
        firsts[t] = total
        total += s
    if total > capacity:
        raise Error("RuntimeError: mojolearn core: " + name + ": the gathered TEXT values need " + String(total)
                    + " bytes, the output holds " + String(capacity))

    def copies(task: Int) {imm chunk, imm m, imm ip, imm sp, imm fp, imm address, imm dst}:
        var at = fp[unsafe_offset=task]
        for i in range(task * chunk, min((task + 1) * chunk, m)):  # this task's drawn rows: one copy a value
            var r = Int(ip[unsafe_offset=i])
            var n = sp[unsafe_offset=r + 1] - sp[unsafe_offset=r]
            unsafe_memcpy(dest=_TV_U8P(unsafe_from_address=dst + at),
                          src=_TV_U8P(unsafe_from_address=address + sp[unsafe_offset=r]), count=n)
            at += n

    host_parallelize(copies, tasks)
    _ = len(firsts)  # read through `fp` above
    _ = len(starts)
    return total
