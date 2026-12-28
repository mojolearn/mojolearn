# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A NESTED LIST AS ONE ARRAY (lane w711; capi `mojolearn_array_nested`): the shape of a language's list of lists, its
refusal when it is not rectangular, and its numbers in the element type asked for. A language reads its own objects and
states two things: per nesting level, the item count of every list there (depth first), and the numbers in reading order
as float64, int64 or uint64. Everything decided from them is here (was python_capi `_nested_shape` / `_pack_values`).

THE RULES: level 0 is the outermost list alone; level k has as many lists as the extents before it multiply to; every
list of a level has the same count, which is that axis's extent; a count of -1 marks a value that is no list beside
lists. Whole numbers convert to any type that holds them; real numbers never convert to an integer type (a list is not
truncated: `Array.astype` is the call that truncates). The conversion is `array_astype_into`'s, rounding once.

PARALLEL: a level's counts are independent compares, split across the host's cores; the conversion splits by chunks.
Once per array made. State: none. No device code."""
from core.array_reduce import array_astype_into, array_astype_dtype_name
from core.checked_size import checked_mul
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_U64

comptime _AN_I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _AN_IntP = MutPointer[Int, MutUntrackedOrigin]
#: MOJOLEARN_DTYPE_F16 (core/member_abi.mojo's table, code 6)
comptime _AN_F16 = 6
#: the most nesting levels: an array's rank
comptime ARRAY_NESTED_RANK_MAX = 8


def _level_extent(counts: Int, n: Int) raises -> Int:
    """The one item count of the `n` lists whose counts are at `counts` (0 lists: 0)."""
    if n == 0:
        return 0
    if counts == 0:
        raise Error("ValueError: mojolearn_array_nested: a level's counts must not be NULL")
    var p = _AN_I64P(unsafe_from_address=counts)
    var want = Int(p[unsafe_offset=0])
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var wrong = List[Int](length=tasks, fill=0)
    var wp = _AN_IntP(unsafe_from_address=Int(wrong.unsafe_ptr()))

    def compare(t: Int) {imm chunk, imm n, imm p, imm want, imm wp}:
        for k in range(t * chunk, min((t + 1) * chunk, n)):  # this task's lists
            if Int(p[unsafe_offset=k]) != want:
                wp[unsafe_offset=t] = 1
                return

    host_parallelize(compare, tasks)
    var bad = want < 0
    for t in range(tasks):  # small-loop(the tasks: one per core at most)
        bad = bad or wrong[t] != 0
    if bad:
        raise Error("ValueError: Array.from_list: the nested lists are not rectangular")
    return want


def array_nested(depth: Int, counts: Int, widths: Int, values: Int, count: Int, dtype: Int, target: Int, dst: Int,
                 dst_bytes: Int, shape: Int) raises:
    """The nested list as one C-order array: its `depth` extents into `shape`, its `count` numbers at `values` (dtype
    float64, int64 or uint64) as `target`'s elements into `dst` (`dst_bytes` long). `counts[k]`: the address of level k's
    `widths[k]` int64 item counts. A bare number is depth 0. Nothing is written when anything is refused but the
    conversion, which names the first element the target cannot hold."""
    if depth < 0 or depth > ARRAY_NESTED_RANK_MAX:
        raise Error("ValueError: Array.from_list: an array has at most " + String(ARRAY_NESTED_RANK_MAX)
            + " axes, got a list nested " + String(depth) + " deep")
    if (depth > 0 and (counts == 0 or widths == 0 or shape == 0)) or count < 0 or (count > 0 and values == 0):
        raise Error("ValueError: mojolearn_array_nested: counts, widths, shape and values must not be NULL")
    if dtype != MEMBER_F64 and dtype != MEMBER_I64 and dtype != MEMBER_U64:
        raise Error("TypeError: mojolearn_array_nested: the values are float64, int64 or uint64, got dtype "
            + String(dtype))
    # (the numbers' bytes, 8 each here and at most 8 each in `dst`, cannot wrap: `array_astype_into` holds them to
    # `dst_bytes` by their product)
    _ = checked_mul(count, 8, "Array.from_list: the nested lists")
    var extents = List[Int](length=ARRAY_NESTED_RANK_MAX, fill=1)
    var lists = 1
    for k in range(depth):  # small-loop(the nesting levels: at most 8)
        var given = Int(_AN_I64P(unsafe_from_address=widths)[unsafe_offset=k])
        if given != lists:
            raise Error("ValueError: Array.from_list: the nested lists are not rectangular")
        extents[k] = _level_extent(_AN_IntP(unsafe_from_address=counts)[unsafe_offset=k], given)
        lists = checked_mul(lists, extents[k], "Array.from_list: the nested lists")
    if lists != count:
        raise Error("ValueError: Array.from_list: the nested lists are not rectangular")
    if dtype == MEMBER_F64 and count > 0 and target != MEMBER_F64 and target != MEMBER_F32 and target != _AN_F16:
        raise Error("TypeError: Array.from_list: the list holds real numbers, which are not converted to "
            + array_astype_dtype_name(target))
    for k in range(depth):  # small-loop(the axes)
        _AN_I64P(unsafe_from_address=shape)[unsafe_offset=k] = Int64(extents[k])
    _ = array_astype_into(values, dtype, depth, _AN_IntP(unsafe_from_address=Int(extents.unsafe_ptr())), target, dst,
                          dst_bytes)
    _ = len(extents)
