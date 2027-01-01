# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The RESULT-field builders and readers shared by the core checks (thin5,
thin6): a rank-1 int64 field, and the "@nesting" declaration of one path.
Fields are found by the core's own `_field_at` (core/function_call.mojo).
No `main()`: imported, never run.

Lane cxc-checks (2026-12-11): folded from the two copies of `_i64_field`
and `_nested` in thin5_core_check.mojo and thin6_core_check.mojo. The path
bytes stay named after the last read through their address (AGENTS.md
part 6), which the thin5 copy did not do.
"""
from core.function_call import _field_at
from core.member_dtypes import MEMBER_I64
from core.result_store import ResultArray, RESULT_NESTING, RESULT_NESTING_FORMS, RESULT_NESTING_COUNTS


def i64_field(name: String, values: List[Int64]) -> ResultArray:
    """A rank-1 int64 field of `values`."""
    var bytes = List[UInt8](length=max(len(values) * 8, 8), fill=UInt8(0))
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(the fixture's values)
        w[i] = values[i]
    return ResultArray(name.copy(), MEMBER_I64, 1, len(values), 0, bytes^)


def nested_of(fields: List[ResultArray], path: String) -> Tuple[Int, Int]:
    """(form, count) the "@nesting" fields declare for `path`; (0, -1) when not listed."""
    var p = _field_at(fields, String(RESULT_NESTING))
    var f = _field_at(fields, String(RESULT_NESTING_FORMS))
    var c = _field_at(fields, String(RESULT_NESTING_COUNTS))
    if p < 0 or f < 0 or c < 0:
        return (0, -1)
    var text = fields[p].data.copy()
    var start = 0
    var k = 0
    for b in range(len(text)):  # small-loop(the listed paths' bytes)
        if text[b] == 0:
            var span = Span(unsafe_ptr=text.unsafe_ptr() + start, length=b - start)
            var name = String(StringSlice(unsafe_from_utf8=span))
            if name == path:
                var forms = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[f].data.unsafe_ptr()))
                var counts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[c].data.unsafe_ptr()))
                _ = len(text)
                return (Int(forms[k]), Int(counts[k]))
            start = b + 1
            k += 1
    _ = len(text)
    return (0, -1)
