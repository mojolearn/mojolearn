# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PARAMETER GRID'S CALL WORDS (model_selection/split_grid.mojo's module note): each grid entry's rank among its
dict's keys in sorted order and the words core/member_host_door.mojo `member_host_call` writes for a SPLIT grid state.
Moved unchanged out of model_selection/split_grid.mojo by lane untangle-front (2026-12-09): the host door is shared code,
and shared code never imports family or stack code. split_grid.mojo imports `_grid_ranks` and `split_grid_words` back.
Metadata over a handful of entries, once per call of a grid state; no state."""
from core.member_schema_text import schema_repr_text


def _text_less(a: String, b: String) -> Bool:
    """Python's str order (code points; UTF-8 byte order is the same order)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(the bytes of two parameter names)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _grid_ranks(dicts: List[Int], keys: List[String]) raises -> List[Int]:
    """Each grid entry's rank among its dict's keys in sorted order (ParameterGrid sorts every dict's keys). Two
    entries naming one key of one dict are refused (a dict has each key once). Once per call of a grid state."""
    var count = len(dicts)
    var ranks = List[Int](length=count, fill=0)
    for e in range(count):  # small-loop(the grid entries: a handful)
        for f in range(count):  # small-loop(the grid entries)
            if f == e or dicts[f] != dicts[e]:
                continue
            if keys[f] == keys[e]:
                # the words lane E1c's search used (core/meta_admit_search.mojo `_grid_candidates`), one text for
                # both callers of this body (lane AUDIT-N-SPLIT MERGE NOTE)
                raise Error("ValueError: mojolearn core C API: grid " + String(dicts[e]) + " names "
                            + schema_repr_text(keys[e]) + " twice")
            if _text_less(keys[f], keys[e]):
                ranks[e] += 1
    return ranks^


def split_grid_words(dicts: List[Int], keys: List[String], counts: List[Int]) raises -> List[Float64]:
    """A grid state's call words (module note). Once per call of a ParameterGrid / ParameterSampler state."""
    var ranks = _grid_ranks(dicts, keys)
    var words = List[Float64](capacity=2 + 3 * len(dicts))
    words.append(0.0)
    words.append(Float64(len(dicts)))
    for e in range(len(dicts)):  # small-loop(the grid entries)
        words.append(Float64(dicts[e]))
        words.append(Float64(counts[e]))
        words.append(Float64(ranks[e]))
    return words^
