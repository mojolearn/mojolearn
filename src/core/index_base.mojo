# SPDX-License-Identifier: Apache-2.0
"""THE INDEX BASE of a 1-based language's state (lane wiring-core; moved unchanged out of capi/mojolearn_core_capi.mojo
`_add_base` by lane split-coremove, 2026-12-08, so a native check can drive it: checks/native_tests/c_smoke_fixes_check.mojo
`test_index_base_positions`, the Mojo driver of the fault arm capi/sabotage/c_index_base_not_applied.patch). The C
library calls it once per read of positions (an attribute, a call's outputs, a function's outputs). No state, no
Python, no allocation.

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
from core.member_abi import MEMBER_I64, MEMBER_I32, MEMBER_F64, MEMBER_F32

#: the core's "no position" word, the same in every language and base (module note)
comptime INDEX_NONE = -1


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
            w[k] = index_base_position(w[k], base)
    elif mask == MEMBER_I32:
        var w = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            if w[k] >= 0:
                w[k] += Int32(base)
    elif mask == MEMBER_F64:
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            if w[k] >= 0.0:
                w[k] += Float64(base)
    elif mask == MEMBER_F32:
        var w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            if w[k] >= 0.0:
                w[k] += Float32(base)


def index_base_take(dst: Int, count: Int, dtype: Int, base: Int):
    """(2026-12-16, Andrew: row positions a user GIVES follow the same index base as the ones they receive) THE INDEX
    BASE taken once from `count` positions of `dtype` at `dst` that a 1-based caller gave (Julia, R, MATLAB), in place:
    every element but -1 (no position, in every base) less `base`, as capi `_positions_from_base_of` takes a position
    param's values; a 0 from a 1-based caller becomes -1 and is refused by the reader's own check (a bijection, a
    range). int32 / int64 elements; other dtypes are no positions. Base 0 writes nothing. The caller's buffer is never
    passed here: core/function_call.mojo `_arrays_from_base` copies first."""
    if base == 0:
        return
    var mask = dtype & 0xFF
    if mask == MEMBER_I64:
        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the given positions, once per call)
            if w[k] != Int64(INDEX_NONE):
                w[k] -= Int64(base)
    elif mask == MEMBER_I32:
        var w = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the given positions, once per call)
            if w[k] != Int32(INDEX_NONE):
                w[k] -= Int32(base)
