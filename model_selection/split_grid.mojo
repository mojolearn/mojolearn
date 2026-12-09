# SPDX-License-Identifier: Apache-2.0
"""A PARAMETER GRID'S SHAPE IN CORE (lane N-SPLIT, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3): the
candidates of a ParameterGrid / ParameterSampler (and a search's param_grid) whose entries a C caller gave through
`mojolearn_estimator_grid` (dict index, key, its candidate values; core/member_schema_state.mojo grid_dicts /
grid_keys / grid_counts), in the order of the Python door (bindings/msel_parameter_grid_door.mojo
`PreparedParameterGrid`: each dict's keys SORTED, the dicts in list order, the rightmost sorted key fastest), on
core/msel_parameter_grid_run.mojo's `ParameterGridShape` (the same mixed-radix arithmetic: one body).

A candidate is answered as POSITIONS: its dict and, per grid entry (in the order the caller gave the entries), the
position of its value in that entry's list (-1 for an entry of another dict). The values themselves stay with the
caller (any kind, as Python's lists hold any object).

  split_grid_words(dicts, keys, counts)   the shape as a call's words: [0] a slot for __getitem__'s ind, [1] the entry
                                          count E, then per entry its dict, value count and its key's sorted rank
                                          (written by core/member_host_door.mojo `member_host_call` for a SPLIT grid
                                          state: lane N-SPLIT SHARED NEED R1-3)
  split_grid_layout(dicts, keys, counts)  the same as a SplitGridLayout (lane E1c's searches expand their own record's
                                          grid with it)
  split_grid_layout_of_words(at, n)       the layout back from the words (the SPLIT member's side)
  split_grid_candidate / split_grid_expand
                                          one candidate by index (IndexError's words past the end) / every candidate

Kept apart from core/split_member.mojo so the host door (compiled into the C library and the Mojo API) imports only
this. No Python object; no state. Serial by nature: metadata over a handful of entries; the expansion is one pass
over the candidates (the door's odometer), each row written once.
"""
from model_selection.msel_parameter_grid_run import ParameterGridShape, parameter_grid_advance
from core.member_schema_text import schema_repr_text

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct SplitGridLayout(Movable):
    """A parameter grid's shape (`shape.widths[d]`: dict d's value counts, its keys in sorted order) and, per dict
    and sorted key, the grid entry it came from (`entry_of[d][j]`: the index of the mojolearn_estimator_grid call).
    `entries` the entry count. A grid of no entry is one empty dict (Python's ParameterGrid({}): one candidate)."""
    var shape: ParameterGridShape
    var entry_of: List[List[Int]]
    var entries: Int

    def __init__(out self):
        self.shape = ParameterGridShape()
        self.entry_of = List[List[Int]]()
        self.entries = 0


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


def _layout_of(dicts: List[Int], counts: List[Int], ranks: List[Int]) raises -> SplitGridLayout:
    """The layout from per-entry dict, count and rank: dicts 0 .. max (a dict index no entry names is an empty
    dict), each dict's widths in sorted key order."""
    var out = SplitGridLayout()
    out.entries = len(dicts)
    var top = 0
    for e in range(len(dicts)):  # small-loop(the grid entries)
        if dicts[e] < 0:
            raise Error("ValueError: mojolearn core C API: grid " + String(dicts[e]) + " is not the index of a dict")
        top = max(top, dicts[e] + 1)
    top = max(top, 1)
    for d in range(top):  # small-loop(the grid's dicts)
        var size = 0
        for e in range(len(dicts)):  # small-loop(the grid entries)
            if dicts[e] == d:
                size += 1
        var widths = List[Int](length=size, fill=0)
        var which = List[Int](length=size, fill=-1)
        for e in range(len(dicts)):  # small-loop(the grid entries)
            if dicts[e] == d:
                if ranks[e] < 0 or ranks[e] >= size or which[ranks[e]] >= 0:
                    raise Error("member ABI: a parameter grid's key ranks are not a permutation")
                widths[ranks[e]] = counts[e]
                which[ranks[e]] = e
        out.shape.add(widths^)
        out.entry_of.append(which^)
    return out^


def split_grid_layout(dicts: List[Int], keys: List[String], counts: List[Int]) raises -> SplitGridLayout:
    """A record's grid as its layout (module note; the contract for lane E1c's searches)."""
    return _layout_of(dicts, counts, _grid_ranks(dicts, keys))


def split_grid_layout_of_words(words: Int, count: Int) raises -> SplitGridLayout:
    """The layout from a grid call's `count` words at `words` (`split_grid_words`); fewer than two: no entry."""
    var entries = 0
    if count >= 2:
        entries = Int(_F64P(unsafe_from_address=words)[1])
    if entries < 0 or (entries > 0 and 2 + 3 * entries > count):
        raise Error("member ABI: a parameter grid's call words are short")
    var dicts = List[Int](length=entries, fill=0)
    var counts = List[Int](length=entries, fill=0)
    var ranks = List[Int](length=entries, fill=0)
    if entries > 0:
        var w = _F64P(unsafe_from_address=words)
        for e in range(entries):  # small-loop(the grid entries)
            dicts[e] = Int(w[2 + 3 * e])
            counts[e] = Int(w[3 + 3 * e])
            ranks[e] = Int(w[4 + 3 * e])
    return _layout_of(dicts, counts, ranks)


def split_grid_candidate(layout: SplitGridLayout, index: Int, mut dicts: List[Int64],
                         mut choices: List[Int64]) raises:
    """Candidate `index` of the expansion (negative counts from the end; past the end "IndexError: list index out of
    range": `ParameterGridShape.locate`, the door's `PreparedParameterGrid.item`) appended: its dict and one row of
    E positions (-1 for an entry of another dict)."""
    var positions = List[Int]()
    var d = layout.shape.locate(index, positions)
    dicts.append(Int64(d))
    var first = len(choices)
    for _ in range(layout.entries):  # small-loop(one candidate's row)
        choices.append(Int64(-1))
    for j in range(len(positions)):  # small-loop(the candidate's sorted keys)
        choices[first + layout.entry_of[d][j]] = Int64(positions[j])


def split_grid_expand(layout: SplitGridLayout, mut dicts: List[Int64], mut choices: List[Int64]):
    """Every candidate in iteration order (`PreparedParameterGrid.expand`: the dicts in order, each by the odometer,
    the rightmost sorted key fastest: `parameter_grid_advance`)."""
    var total = layout.shape.count()
    var width = layout.entries
    dicts = List[Int64](capacity=max(total, 1))
    choices = List[Int64](length=total * width, fill=Int64(-1))
    var c = 0
    for d in range(layout.shape.grids()):  # driver-loop: over the grid's dicts, in order
        ref widths = layout.shape.widths[d]
        var rank = len(widths)
        var positions = List[Int](length=rank, fill=0)
        while True:  # driver-loop: over one dict's candidates (the door's odometer)
            dicts.append(Int64(d))
            for j in range(rank):  # small-loop(one candidate's sorted keys)
                choices[c * width + layout.entry_of[d][j]] = Int64(positions[j])
            c += 1
            if not parameter_grid_advance(widths, positions):
                break
