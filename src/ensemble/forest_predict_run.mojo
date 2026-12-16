# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A fitted forest's predict route as plain values (no Python import): the rule the forest members
(core/forest_member_run.mojo `_prepare`), the public predict's deferred finite test
(providers/python/member_tree_boundary_door.mojo) and the AdaBoost fit read.

`ForestState` is the fitted state a predict needs: the image's entry and capability bits, the numeric mode
and engine as words, the route they select, the dimensions and the validity words of the route's snapshot.

Routes (the door's former string tests on the engine and the capabilities):
  FOREST_ROUTE_SEQUENTIAL  the image's sequential walk over the five arrays
                           (XF_PREDICT), nothing kept.
  FOREST_ROUTE_STRICT      a host image's strict snapshot (XF_STRICT_*),
                           kept in the member's slot.
  FOREST_ROUTE_RESIDENT    the device snapshot (XF_RESIDENT_*), kept in the
                           member's slot; `ordered` names its
                           aggregation (-1 the image's default, 1 strict,
                           0 the 32-grove graph).

Nothing here loops over rows.
"""
from core.entry_table import EntryRef
from ensemble.forest_fit_request import (
    XF_CAP_ORDERED_RESIDENT, XF_CAP_FUSED_LABELS, XF_CAP_RESIDENT_LABELS, XF_CAP_STRICT,
)

comptime FOREST_ROUTE_SEQUENTIAL = 0
comptime FOREST_ROUTE_STRICT = 1
comptime FOREST_ROUTE_RESIDENT = 2


def forest_route(groves: Bool, caps: Int) -> Int:
    """The predict route of an engine on an image: the sequential engine of
    an image without the ordered resident snapshot walks the arrays (through
    its strict snapshot where it has one); every other pair predicts on the
    resident snapshot."""
    if not groves and (caps & XF_CAP_ORDERED_RESIDENT) == 0:
        if (caps & XF_CAP_STRICT) != 0:
            return FOREST_ROUTE_STRICT
        return FOREST_ROUTE_SEQUENTIAL
    return FOREST_ROUTE_RESIDENT


struct ForestState(Movable):
    """One fitted forest as a predict reads it (see the module docstring)."""
    var key: EntryRef
    #: the identity word of the minting binding (pinned by the door)
    var native: Int
    var caps: Int
    var fast: Bool
    var groves: Bool
    var route: Int
    var ordered: Int
    var features: Int
    var trees: Int
    var outputs: Int
    #: the validity words the route's snapshot is kept under
    var words: List[Int]

    def __init__(out self, key: EntryRef, native: Int, caps: Int, fast: Bool, groves: Bool, features: Int,
                 trees: Int, outputs: Int):
        var route = forest_route(groves, caps)
        # The aggregation (`_resident_ordered_flag`): strict for the
        # sequential engine, the 32-grove graph named explicitly under
        # IDENTICAL, the binary's default otherwise.
        var ordered = -1
        if (caps & XF_CAP_ORDERED_RESIDENT) != 0:
            if not groves:
                ordered = 1
            elif not fast:
                ordered = 0
        var words = List[Int](capacity=5)
        if route != FOREST_ROUTE_SEQUENTIAL:
            words.append(features)
            words.append(trees)
            words.append(outputs)
        if route == FOREST_ROUTE_RESIDENT:
            words.append(1 if fast else 0)
            words.append(ordered)
        self.key = key.copy()
        self.native = native
        self.caps = caps
        self.fast = fast
        self.groves = groves
        self.route = route
        self.ordered = ordered
        self.features = features
        self.trees = trees
        self.outputs = outputs
        self.words = words^


def forest_labels_route(state: ForestState) -> Bool:
    """`ForestProtocol._predict_forest_labels`: whether the resident
    snapshot answers a classifier's codes directly (the compiled fused
    labels under IDENTICAL, the grove labels under FAST)."""
    if not state.fast:
        if (state.caps & XF_CAP_FUSED_LABELS) == 0:
            return False
        if state.route != FOREST_ROUTE_RESIDENT:
            return False
    elif not state.groves:
        return False
    return (state.caps & XF_CAP_RESIDENT_LABELS) != 0


def forest_shape_check(state: ForestState, sizes: List[Int], offsets: Int) raises:
    """The five arrays' element counts against the fitted dimensions, and
    the last tree offset against the node count."""
    var nodes = sizes[1]
    var last = -1
    if sizes[0] > 0:
        last = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=offsets)[sizes[0] - 1])
    if (sizes[0] != state.trees + 1 or nodes < 1 or sizes[2] != nodes or sizes[3] != nodes
            or sizes[4] != nodes * state.outputs or last != nodes):
        raise Error("forest model array shapes do not match metadata")


# TOMBSTONE: `forest_snapshot_prepare`, `forest_vote`, `forest_labels`, `forest_wrote_check` (the forest door's
# predict RUN and its tree-resident-table snapshot; predict and the snapshot moved to the forest members,
# core/forest_member_run.mojo `_prepare` / `_vote` / `_codes`) deleted 2026-12-04 by wave 5 audit A3b; code
# recoverable at 7a10351b2d.
