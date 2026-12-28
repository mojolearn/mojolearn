# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PURE STEPS OF THE CROSS-VALIDATION TOOLS' REQUEST (lane misc-a2, 2026-12-07), out of core/msel_cv_entry.mojo so
the native check (checks/native_tests/misca_check.mojo) reads them without the state table, and its fault arm
(tools/identity_lanes/native_faults.checks misca-learning-units) changes one step they read:

  msel_requested_sizes(address, count, exact)   learning_curve's train_sizes in the kind they were given: an INTEGERS
                                                value (`exact`, its int64 words lent by the generic call's aux_exact)
                                                is absolute row counts, any other float fractions (scikit-learn
                                                `_translate_train_sizes`: the array's dtype kind decides)
  msel_size_major(sizes, orders)                learning_curve's units' train rows, size-major: for each size, for each
                                                fold, the first min(size, len(order)) rows of the fold's order
                                                (`train[:n]` of a shorter fold: all its rows; the door's
                                                bindings/msel_search_door.mojo `msel_learning_curve` units)

Pure: typed values in, typed values out; no state, no Python. Cost: once per call; the unit rows are one copy each
(the carrier's explicit folds own them), the loops run over the sizes x folds units (a few) and each unit's rows."""

from std.memory import unsafe_memcpy

comptime _I64Words = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64Words = MutPointer[Float64, MutUntrackedOrigin]


struct MselRequestedSizes(Movable):
    """learning_curve's requested sizes: `values` their float64 view, `counts` the int sizes of an absolute request
    (empty for fractions), `fractions` whether they are fractions."""
    var values: List[Float64]
    var counts: List[Int]
    var fractions: Bool

    def __init__(out self):
        self.values = List[Float64]()
        self.counts = List[Int]()
        self.fractions = True


def msel_requested_sizes(address: Int, count: Int, exact: Bool) -> MselRequestedSizes:
    """train_sizes as given (module note). `address` 0 or `count` 0: none."""
    var out = MselRequestedSizes()
    out.fractions = not exact
    if address == 0 or count <= 0:
        return out^
    if exact:
        var words = _I64Words(unsafe_from_address=address)
        for i in range(count):  # small-loop(the requested sizes)
            out.counts.append(Int(words[unsafe_offset=i]))
            out.values.append(Float64(Int(words[unsafe_offset=i])))
        return out^
    var words = _F64Words(unsafe_from_address=address)
    for i in range(count):  # small-loop(the requested sizes)
        out.values.append(words[unsafe_offset=i])
    return out^


def msel_size_major(sizes: List[Int], orders: List[List[Int64]]) -> List[List[Int64]]:
    """The units' train rows in size-major order (module note): unit si * len(orders) + fo."""
    var units = List[List[Int64]](capacity=len(sizes) * len(orders))
    for si in range(len(sizes)):  # driver-loop: over the train sizes
        for fo in range(len(orders)):  # driver-loop: over the folds
            var take = min(sizes[si], len(orders[fo]))  # `train[:n]` of a shorter fold: all its rows
            var tr = List[Int64](length=max(take, 0), fill=Int64(0))
            if take > 0:
                unsafe_memcpy(dest=tr.unsafe_ptr(), src=orders[fo].unsafe_ptr(), count=take)
            units.append(tr^)
    return units^
