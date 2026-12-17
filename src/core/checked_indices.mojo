# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one parallel range check of integers that come from outside and later address memory: labels, child ids, neighbour ids.

    checked_indices(p, count, low, high, what)        every low <= p[k] < high, or "ValueError: <what> ..."
    words_in_range(address, count, lo, hi) -> Bool     the same question, for a caller with its own words

One pass over `count` words, so it is called ONCE per array, at load; count 0 passes. low and high may be any Int (low = -1
admits a -1 marker). The class codes of core/admitted_ids.mojo `admitted_codes_in_range` use it too. `p` need not be aligned (a
stored archive member sits at any file offset); the caller keeps the array alive through the call. Stateless; it imports the
host pool only. Apart from core/checked_size.mojo, whose arithmetic most units use without a thread pool.

Parallel plan: contiguous spans over the host's cores; a small array is one loop on the calling thread."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import HOST_MIN_TASK_WORK, host_predict_chunk, host_predict_task_count_work


@no_inline
def _value_error(what: StaticString, words: StaticString, value: Int, after: StaticString, bound: Int) -> Error:
    return Error("ValueError: " + String(what) + " " + String(words) + String(value) + String(after) + String(bound))


def words_in_range[dt: DType](address: Int, count: Int, lo: Int, hi: Int) -> Bool:
    """True when every one of the `count` native integers of type `dt` at `address` (any alignment: an alignment-1 load is
    the same instruction on x86-64 and arm64) lies in [lo, hi), for any lo and hi; `count <= 0` is True. One read of
    each word, split into contiguous tasks over the host's cores; a small vector reads no worker count and touches no
    pool. For a caller with its own words for the refusal; `checked_indices` raises."""
    # parallel: range rule over contiguous tasks across host cores (one pass, no serial walk)
    comptime assert dt.is_integral(), "words_in_range reads integers"
    if count <= 0:
        return True
    if hi <= lo:
        return False
    # The inclusive bounds as words of dt, so the loop compares in the array's own type. hi > lo: hi - 1 does not wrap.
    var least = lo
    var most = hi - 1
    comptime if dt == DType.uint64:
        least = max(least, 0)
    else:
        least = max(least, Int(Scalar[dt].MIN_FINITE))
        most = min(most, Int(Scalar[dt].MAX_FINITE))
    if least > most:
        return False
    var src = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)
    var low = Scalar[dt](least)
    var high = Scalar[dt](most)
    if count < 2 * HOST_MIN_TASK_WORK:
        for i in range(count):  # range check: a small vector, one task
            var v = src.unsafe_load[alignment=1](i)
            if v < low or v > high:
                return False
        return True
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var outside = List[UInt8](length=tasks, fill=UInt8(0))
    var flag_ptr = outside.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def _span(t: Int) {imm src, imm count, imm low, imm high, imm chunk, imm flag_ptr}:
        var first = t * chunk
        var last = min(first + chunk, count)
        var fits = True
        for i in range(first, last):  # range check: this task's words
            var v = src.unsafe_load[alignment=1](i)
            if v < low or v > high:
                fits = False
        if not fits:
            flag_ptr.unsafe_store(t, UInt8(1))

    if tasks <= 1:
        _span(0)
    else:
        host_parallelize(_span, tasks)
    var all_fit = True
    for t in range(tasks):  # driver-loop: over the tasks' flags (at most one per core)
        if outside[t] != 0:
            all_fit = False
    return all_fit


def checked_indices[dt: DType](p: MutPointer[Scalar[dt], MutUntrackedOrigin], count: Int, low: Int, high: Int,
                               what: StaticString) raises:
    """Refuses the `count` integers at `p` unless every one is at least `low` and below `high`."""
    if count < 0:
        raise Error("ValueError: " + String(what) + " has a negative size")
    if not words_in_range[dt](Int(p), count, low, high):
        raise _value_error(what, "holds a value outside its range: at least ", low, " and below ", high)
