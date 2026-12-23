# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STR-LABEL TABLE AS A VALUE (lane w715, 2026-12-22; moved unchanged out of core/str_labels_native_run.mojo): the
code points of n labels (`StrTable`), their one comparison (`str_cross`) and stable sort, and the lookup form of fitted
classes (`StrClasses`, `str_classes`). A leaf: it imports nothing.

core/member_labels_types.mojo's `MemberLabels` holds a table and its lookup by value, and every unit that holds a
state's record compiles that struct; the hashing of distinct labels and the parallel lookup stay in
core/str_labels_native_run.mojo, compiled only by the units that encode labels.
"""


struct StrTable(Copyable, Movable):
    """The code points of n labels, one contiguous UInt32 run each. Copyable (lane M-PREP): a fitted Prep label state
    keeps its class table in this form, built once per fit (no layout change: the same three lists)."""
    var points: List[UInt32]
    var starts: List[Int]
    var lengths: List[Int]

    def __init__(out self):
        self.points = List[UInt32]()
        self.starts = List[Int]()
        self.lengths = List[Int]()

    def compare(self, a: Int, b: Int) -> Int:
        return str_cross(self, a, self, b)


def str_cross(rows: StrTable, i: Int, known: StrTable, j: Int) -> Int:
    """Code-point order (Python's str order) of label i of `rows` against
    label j of `known`: -1, 0 or 1. The one comparison every str-label path
    uses."""
    var la = rows.lengths[i]
    var lb = known.lengths[j]
    var sa = rows.starts[i]
    var sb = known.starts[j]
    for q in range(min(la, lb)):  # native data loop, no CPython (not a driver loop): over one label's code points (native)
        var x = rows.points[sa + q]
        var y = known.points[sb + q]
        if x != y:
            return -1 if x < y else 1
    if la == lb:
        return 0
    return -1 if la < lb else 1


def _sorted(table: StrTable, n: Int) -> List[Int]:
    # A stable bottom-up merge sort of 0..n-1 by code-point order: equal
    # labels keep their input order, so each run starts at its first label.
    var rows = List[Int](capacity=n)
    for i in range(n):  # native data loop, no CPython (not a driver loop): over the label indices
        rows.append(i)
    # The identity rows: the sorted positions are the sorted label indices.
    return _sort_by_rows(table, rows)


def _sort_by_rows(table: StrTable, rows: List[Int]) -> List[Int]:
    """The positions 0..len(rows)-1 ordered by the code points of their rows
    of `table` (a permutation of positions, not rows): a stable bottom-up
    merge sort (equal labels keep their order)."""
    var n = len(rows)
    var order = List[Int](capacity=n)
    for i in range(n):  # native data loop, no CPython (not a driver loop): over the positions
        order.append(i)
    var buffer = List[Int](length=n, fill=0)
    var width = 1
    while width < n:  # driver-loop: over merge widths
        var lo = 0
        while lo < n:  # driver-loop: over merged runs
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var i = lo
            var j = mid
            var k = lo
            while i < mid and j < hi:  # driver-loop: over one merge
                if table.compare(rows[order[j]], rows[order[i]]) < 0:
                    buffer[k] = order[j]
                    j += 1
                else:
                    buffer[k] = order[i]
                    i += 1
                k += 1
            while i < mid:  # driver-loop: over one merge's tail
                buffer[k] = order[i]
                i += 1
                k += 1
            while j < hi:  # driver-loop: over one merge's tail
                buffer[k] = order[j]
                j += 1
                k += 1
            lo = hi
        for t in range(n):  # native data loop, no CPython (not a driver loop): over the positions
            order[t] = buffer[t]
        width *= 2
    return order^


@fieldwise_init
struct StrClasses(Copyable, Movable):
    """Fitted str classes for lookup: the distinct classes in code-point
    order (`distinct`, rows of the classes table) and the index each answers
    with (`index`: a duplicated class keeps its LAST index, as
    `{c: i for i, c in enumerate(classes)}` does). Copyable (lane M-PREP): a
    fitted state keeps its lookup form, built once per fit, beside its table."""
    var distinct: List[Int]
    var index: List[Int]


def str_classes(known: StrTable, k: Int) -> StrClasses:
    """The lookup form of the k classes of `known` (`StrClasses`)."""
    var order = _sorted(known, k)
    var distinct = List[Int]()
    var index = List[Int]()
    for t in range(k):  # driver-loop: over the sorted classes
        if t == 0 or known.compare(order[t - 1], order[t]) != 0:
            distinct.append(order[t])
            index.append(order[t])
        else:
            index[len(index) - 1] = max(index[len(index) - 1], order[t])
    return StrClasses(distinct^, index^)
