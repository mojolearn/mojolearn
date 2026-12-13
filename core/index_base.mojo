# SPDX-License-Identifier: Apache-2.0
"""THE INDEX BASE of a 1-based language's state (lane wiring-core; moved unchanged out of capi/mojolearn_core_capi.mojo
`_add_base` by lane split-coremove, 2026-12-08, so a native check can drive it: checks/native_tests/c_smoke_fixes_check.mojo
`test_index_base_positions`, the Mojo driver of the fault arm capi/sabotage/c_index_base_not_applied.patch). The C
library calls it once per read of positions (an attribute, a call's outputs, a function's outputs). No state, no
Python, no allocation."""
from core.member_abi import MEMBER_I64, MEMBER_I32, MEMBER_F64, MEMBER_F32


def index_base_add(dst: Int, count: Int, dtype: Int, base: Int):
    """Lane wiring-core (coordinator's rule: no adapter shifts an index): THE INDEX BASE added once to `count`
    positions of `dtype` at `dst` (a 1-based language's state: Julia, R). The core's "none" word -1 becomes 0, the
    1-based languages' none inside an array. A float or int word per element; other dtypes are no positions."""
    var mask = dtype & 0xFF
    if mask == MEMBER_I64:
        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            w[k] += Int64(base)
    elif mask == MEMBER_I32:
        var w = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            w[k] += Int32(base)
    elif mask == MEMBER_F64:
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            w[k] += Float64(base)
    elif mask == MEMBER_F32:
        var w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(count):  # small-loop(the read's positions, once per read)
            w[k] += Float32(base)
