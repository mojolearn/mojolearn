# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INDEX BASE of a 1-based language's state (lane wiring-core; moved unchanged out of capi/mojolearn_core_capi.mojo
`_add_base` by lane split-coremove, 2026-12-08, so a native check can drive it: checks/native_tests/c_smoke_fixes_check.mojo
`test_index_base_positions`, the Mojo driver of the fault arm capi/sabotage/c_index_base_not_applied.patch). The C
library calls it once per read of positions (an attribute, a call's outputs, a function's outputs), and the way back
once per call that GIVES positions (`index_base_given_ok`, `index_base_take`). No state, no Python; the only
allocation is `index_base_take`'s word per task.

POSITIONS AND LABELS (Andrew, 2026-12-09, decided items 3 and 4; lane thin6-core):
- A POSITION is a value that indexes an array (OPTICS' ordering_ / predecessor_, a neighbor index, butina's members:
  the schema's "positions": true). It is written in the state's index base, here, never in an adapter: 0-based for
  Python, C, C++, Rust, Go, Lean, Mojo and MATLAB's state as made; base 1 for a state made with the reserved
  "__index_base__" value (Julia, R).
- "NO POSITION" is -1 in every language and every base (never a valid index in either): the base is added to
  positions >= 0 only, so -1 stays -1 (was: -1 + 1 = 0, which R / Julia / MATLAB then mapped to NA / nothing / 0 by
  hand). No adapter maps it.
- A CLUSTER LABEL (role "cluster_labels": KMeans.predict, labels_) is a VALUE, not a position: the core's ids,
  0-based as the core computes them, in every language; the index base never applies to it and no adapter adds 1
  (R's `.ml_output` cluster_labels + 1 is deleted by its lane). A label that is also used as an index by the caller
  is the caller's arithmetic."""
from core.member_dtypes import MEMBER_I64, MEMBER_I32, MEMBER_F64, MEMBER_F32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: the core's "no position" word, the same in every language and base (module note)
comptime INDEX_NONE = -1
#: "no node" of the graph functions' predecessors, SciPy's word (scipy.sparse.csgraph): kept in every base as INDEX_NONE is, where
#: they are answered and where reconstruct_path and construct_dist_matrix are given them back
comptime INDEX_NONE_NODE = -9999


@always_inline
def index_base_none(v: Int64) -> Bool:
    """Whether `v` is a word for no position (INDEX_NONE, INDEX_NONE_NODE)."""
    return v == Int64(INDEX_NONE) or v == Int64(INDEX_NONE_NODE)


@always_inline
def index_base_position(v: Int64, base: Int) -> Int64:
    """One position in index base `base`: `v + base` for a position (v >= 0), the none word -1 unchanged (module
    note; the one rule every column applies, so a check can drive it alone)."""
    return v + Int64(base) if v >= 0 else v


def index_base_add(dst: Int, count: Int, dtype: Int, base: Int):
    """Lane wiring-core (coordinator's rule: no adapter shifts an index): THE INDEX BASE added once to `count`
    positions of `dtype` at `dst` (a 1-based language's state: Julia, R). Lane thin6-core (decided item 4): only a
    position >= 0 moves; the core's "none" word -1 stays -1 in every base (a NaN float position stays NaN: it compares
    false). A float or int word per element; other dtypes are no positions. Base 0 writes nothing."""
    if base == 0:
        return
    var mask = dtype & 0xFF
    if mask == MEMBER_I64:
        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            w[unsafe_offset=k] = index_base_position(w[unsafe_offset=k], base)
    elif mask == MEMBER_I32:
        var w = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            if w[unsafe_offset=k] >= 0:
                w[unsafe_offset=k] += Int32(base)
    elif mask == MEMBER_F64:
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            if w[unsafe_offset=k] >= 0.0:
                w[unsafe_offset=k] += Float64(base)
    elif mask == MEMBER_F32:
        var w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            if w[unsafe_offset=k] >= 0.0:
                w[unsafe_offset=k] += Float32(base)


@always_inline
def index_base_given_ok(v: Int64, base: Int, none_kept: Bool) -> Bool:
    """Whether `v`, a position a caller of index base `base` GAVE, names a position of the core's: `v >= base`, or the
    none word where the value takes one (`none_kept`: a param whose None is -1, id_col's). The exact inverse of
    `index_base_position`: a 1-based caller's 0 or negative has no position (R's negative positions drop, Python's
    count from the end), so it is refused in words, never turned into -1 ("none") or the last row. Base 0 accepts
    every value (Python's negative positions are the reader's to read). The one rule of every given position: capi
    `_positions_from_base_of` (params), `index_base_take` (arrays), core/meta_make_names.mojo `meta_columns_based`
    (ColumnTransformer's columns)."""
    if base == 0:
        return True
    return v >= Int64(base) or (none_kept and index_base_none(v))


def index_base_take(src: Int, dst: Int, count: Int, dtype: Int, base: Int, none_kept: Bool) -> Int:
    """(2026-12-16, Andrew: row positions a user GIVES follow the same index base as the ones they receive) THE INDEX
    BASE taken once from `count` positions of `dtype` at `src` that a 1-based caller gave (Julia, R, MATLAB), written
    to `dst` (`src` itself is allowed): every element less `base`, the none word -1 kept. ONE pass, read and write
    together, split into contiguous tasks over the host's cores (a small array runs on the calling thread and touches
    no pool). Answers -1 when every element is a position of the caller's base (`index_base_given_ok`), else the place
    of the first that is not, and the words at `dst` are then unspecified: the caller refuses in words. int32 / int64
    elements; other dtypes are no positions (nothing written, -1). The caller's own buffer is never `dst`:
    core/function_call.mojo `_arrays_from_base` writes a held copy."""
    var mask = dtype & 0xFF
    if count <= 0 or (mask != MEMBER_I64 and mask != MEMBER_I32) or (base == 0 and src == dst):
        return -1
    var wide = mask == MEMBER_I64
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var first = List[Int](length=tasks, fill=-1)
    var first_ptr = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(first.unsafe_ptr()))

    def _span(t: Int) {imm src, imm dst, imm count, imm chunk, imm base, imm none_kept, imm wide, imm first_ptr}:
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        var bad = -1
        if wide:
            var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)
            var d = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
            for k in range(lo, hi):  # given positions: this task's elements
                var v = s.unsafe_load(k)
                if bad < 0 and not index_base_given_ok(v, base, none_kept):
                    bad = k
                d.unsafe_store(k, v if index_base_none(v) else v - Int64(base))
        else:
            var s = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)
            var d = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
            for k in range(lo, hi):  # given positions: this task's elements
                var v = s.unsafe_load(k)
                if bad < 0 and not index_base_given_ok(Int64(v), base, none_kept):
                    bad = k
                d.unsafe_store(k, v if index_base_none(Int64(v)) else v - Int32(base))
        if bad >= 0:
            first_ptr.unsafe_store(t, bad)

    if tasks <= 1:
        _span(0)
    else:
        host_parallelize(_span, tasks)
    var at = -1
    for t in range(tasks):  # driver-loop: over the tasks' first refused places (at most one per core)
        if first[t] >= 0 and (at < 0 or first[t] < at):
            at = first[t]
    _ = len(first)  # written through `first_ptr` up to here
    return at
