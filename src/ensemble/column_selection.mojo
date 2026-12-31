# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH COLUMNS OF X AN ENTRY OF A ColumnTransformer SELECTS, from the words its `transformers` value holds (core/meta_make_names.mojo
`meta_columns_value`): one body for the transform (ensemble/meta_union_run.mojo, whose it was) and for the answer the family gives the engine
that walks the entries' nodes (ensemble/rule_rows_selectors.mojo `_columns_answered`). It imports nothing.

CARE: once per entry per fit or call; the loops are over X's columns. State: none. Unsafe memory operations: none."""

comptime UNION_SEL_ALL = 0
comptime UNION_SEL_INDICES = 1
comptime UNION_SEL_SLICE = 2
comptime UNION_SEL_MASK = 3
comptime UNION_SEL_REMAINDER = 4
#: lane w28-compose: columns by NAME (a DataFrame's): payload [first, count, then count resolved column indices], `first`
#: / `count` the names' place in the transformers value's names table (its `texts`), the indices written by the fit's
#: admission from the fit's feature names (ensemble/meta_admit_union.mojo `meta_columns_renew`; -1: not resolved)
comptime UNION_SEL_NAMES = 5
#: a slice bound given as None
comptime UNION_NONE = -9.0e18


def selected_columns(sel: Int, p: List[Float64], d: Int) raises -> List[Int32]:
    """The columns of X (d columns) that selection `sel` with payload `p` names, not a remainder: scikit-learn's
    `_get_column_indices` for an int list, a slice and a boolean mask (an index out of range refused in its words)."""
    var out = List[Int32]()
    if sel == UNION_SEL_ALL:
        out = List[Int32](capacity=d)
        for j in range(d):  # small-loop(X's columns, once per fit or call)
            out.append(Int32(j))
        return out^
    if sel == UNION_SEL_INDICES:
        for j in range(len(p)):  # small-loop(the entry's listed columns)
            var c = Int(p[j])
            if c < -d or c >= d:
                raise Error("IndexError: index " + String(c) + " is out of bounds for axis 1 with size " + String(d))
            out.append(Int32(c + d if c < 0 else c))
        return out^
    if sel == UNION_SEL_SLICE:
        if len(p) != 3:
            raise Error("mojolearn: internal error (please report it): a column slice holds start, stop and step")
        var step = 1 if p[2] == UNION_NONE else Int(p[2])
        if step == 0:
            raise Error("ValueError: slice step cannot be zero")
        # Python's slice.indices(d)
        var start: Int
        var stop: Int
        if step > 0:
            start = 0 if p[0] == UNION_NONE else Int(p[0])
            stop = d if p[1] == UNION_NONE else Int(p[1])
            if start < 0:
                start = max(start + d, 0)
            start = min(start, d)
            if stop < 0:
                stop = max(stop + d, 0)
            stop = min(stop, d)
            var j = start
            while j < stop:  # small-loop(the slice's columns)
                out.append(Int32(j))
                j += step
        else:
            start = d - 1 if p[0] == UNION_NONE else Int(p[0])
            stop = -1 if p[1] == UNION_NONE else Int(p[1])
            if p[0] != UNION_NONE and start < 0:
                start = max(start + d, -1)
            start = min(start, d - 1)
            if p[1] != UNION_NONE and stop < 0:
                stop = max(stop + d, -1)
            var j = start
            while j > stop:  # small-loop(the slice's columns)
                out.append(Int32(j))
                j += step
        return out^
    if sel == UNION_SEL_NAMES:
        # lane w28-compose: the columns the fit's feature names gave these names (written before the fit)
        var count = Int(p[1]) if len(p) >= 2 else -1
        if count < 0 or len(p) != 2 + count:
            raise Error("mojolearn: internal error (please report it): a columns-by-name selection holds its names' place and their resolved columns")
        for j in range(count):  # small-loop(the entry's named columns)
            var c = Int(p[2 + j])
            if c < 0:
                raise Error("ValueError: Specifying the columns using strings is only supported for dataframes.")
            if c >= d:
                raise Error("IndexError: index " + String(c) + " is out of bounds for axis 1 with size " + String(d))
            out.append(Int32(c))
        return out^
    if sel == UNION_SEL_MASK:
        if len(p) != d:
            raise Error("IndexError: boolean index did not match indexed array along axis 1; size of axis is "
                        + String(d) + " but size of corresponding boolean axis is " + String(len(p)))
        for j in range(d):  # small-loop(the mask's columns)
            if p[j] != 0.0:
                out.append(Int32(j))
        return out^
    raise Error("mojolearn: internal error (please report it): unknown column selection " + String(sel))


def columns_left(taken: List[Bool]) -> List[Int32]:
    """The columns nothing took, ascending (scikit-learn's `_remainder`)."""
    var out = List[Int32]()
    for j in range(len(taken)):  # small-loop(X's columns)
        if not taken[j]:
            out.append(Int32(j))
    return out^
