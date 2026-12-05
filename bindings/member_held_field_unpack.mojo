# SPDX-License-Identifier: Apache-2.0
"""The held-state address of a fitted field, for the view-hold checks of the Prep and Scaler public adapters
(providers/python/prep_*_public_door.mojo, scaler_*_public_door.mojo). A leaf: it imports only the array address
reader, so every adapter imports it without a module cycle (AGENTS.md part 6)."""
from std.python import PythonObject
from bindings.classical_arrays_door import classical_address

# A field with no data address (a list, a tuple, any array-like that is not an ndarray or a mojolearn Array): no
# held view is ever this word (views are data addresses or 0), so the hold MISSES and the adapter's miss path
# imports the field the way the old door converted it. Never a refusal.
comptime HELD_FIELD_MISS = -1


def held_field_address(value: PythonObject) raises -> Int:
    """The data address of the fitted field `value` for the hold compare: 0 for None (not fitted for it, as on the
    held side), HELD_FIELD_MISS for a field with no data address (the old door converted it; the miss path does)."""
    if value is None:
        return 0
    try:
        return Int(py=classical_address(value))
    except:
        return HELD_FIELD_MISS
