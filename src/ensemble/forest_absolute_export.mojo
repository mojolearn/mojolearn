# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KEPT ABSOLUTE-ERROR FIT AND ITS EXPORT (criterion='absolute_error'). The four forest images grow such a fit by
the one grower (ensemble/forest_absolute_host.mojo / forest_absolute_device.mojo) and keep it here, in one registry
of its own, under a handle above every image registry's (`FOREST_ABS_HANDLE`): the forest entry's dispatch
(ensemble/forest_entry.mojo `_run`) sends the three export operations of such a handle here, so the forest member
reads the fit through the calls it makes for every fit (XF_EXPORT_SIZES / _INTO / _RELEASE) and no image's own export
changes.

WHAT THE EXPORT'S OPTIONAL ARRAYS HOLD FOR THIS CRITERION (the forest member reads them by the fitted criterion,
ensemble/forest_member_run.mojo): the leaves array is every node's value (its weighted median; the layout keeps a
slot a node); the counts each node's rows; the gains a split's weighted impurity decrease (float64 bits); the node
moments [rows, weight, then (0, the node's summed absolute deviations) an output] for EVERY node, splits included:
a median does not fold up from the leaves as a mean does.

One unsafe line: `_put`, the one copy of a list to the caller's array."""
from std.memory import unsafe_memcpy
from core.shared_slot import SharedSlot
from ensemble.forest_absolute_plan import AbsForest
from ensemble.forest_export_binding_impl import (
    forest_export_counts_address, forest_export_gains_address, forest_export_missing_address,
    forest_export_moments_address,
    validate_forest_export_destinations,
)
from ensemble.forest_export_run import ForestExportRegistry
from ensemble.forest_fit_request import ForestFitArgs, xf_importance_put
from ensemble.forest_importance_body import forest_importances_from_gains

#: criterion='absolute_error' in both layouts' criterion words (the forest tables' code 3)
comptime FOREST_CRIT_ABSOLUTE = 3
#: the ExtraTrees layout's criterion slot (core/schema/extra_trees.json `criterion`)
comptime FOREST_ET_CRITERION_SLOT = 21
#: the handles of this registry lie above every image registry's (those count up from 1)
comptime FOREST_ABS_HANDLE = 1 << 56

# V2 (lane w1101): AbsForest gained `missing`, the entry `missing`.
comptime FOREST_ABS_EXPORTS = SharedSlot[ForestExportRegistry[AbsForest], "MojolearnForestAbsoluteExportV2", 2]


@always_inline
def forest_absolute_asked(args: ForestFitArgs) -> Bool:
    """Whether a regressor fit's request asks criterion='absolute_error': the RF layout's criterion word, or (word
    -1) the ExtraTrees layout's slot. Two compares, once per fit."""
    if args.criterion == FOREST_CRIT_ABSOLUTE:
        return True
    return (args.criterion == -1 and len(args.ints) > FOREST_ET_CRITERION_SLOT
            and args.ints[FOREST_ET_CRITERION_SLOT] == FOREST_CRIT_ABSOLUTE)


@always_inline
def forest_absolute_owns(handle: Int) -> Bool:
    """Whether an export handle is this registry's. One compare an export operation."""
    return handle >= FOREST_ABS_HANDLE


def forest_absolute_keep(var forest: AbsForest, args: ForestFitArgs, n_cols: Int) raises -> Int:
    """The fitted forest kept until XF_EXPORT_RELEASE; its handle. The fit-time importances a request asked for
    (XF_W_IMPORTANCE) are written first, by the one fold every forest's are (ensemble/forest_importance_body.mojo)."""
    if args.importance != 0:
        var per_tree = List[Float32]()
        var importances = forest_importances_from_gains(
            forest.offsets, forest.left, forest.colid, forest.counts, forest.gains, forest.trees, n_cols, per_tree,
            args.tree_importance)
        xf_importance_put(args, n_cols, importances, per_tree)
    var trees = forest.trees
    var nodes = len(forest.left)
    var outputs = forest.n_out
    var meta = forest.meta.copy()
    var missing = len(forest.missing) > 0  # the fit's X held a NaN
    var id = FOREST_ABS_EXPORTS.get_or_create_ptr()[].insert_native(forest^, trees, nodes, outputs, meta^, missing)
    return FOREST_ABS_HANDLE | id


def forest_absolute_sizes(handle: Int, out_addr: Int) raises:
    """XF_EXPORT_SIZES of a kept absolute-error fit."""
    FOREST_ABS_EXPORTS.get_or_create_ptr()[].sizes_into(handle - FOREST_ABS_HANDLE, out_addr)


def _put[D: DType](address: Int, held: List[Scalar[D]]):
    """The list's words to the caller's array at `address`, one copy."""
    if len(held) > 0:
        unsafe_memcpy(dest=MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address), src=held.unsafe_ptr(), count=len(held))


def forest_absolute_into(handle: Int, dst: List[Int], trees: Int, nodes: Int, outputs: Int) raises:
    """XF_EXPORT_INTO of a kept absolute-error fit: the five model arrays and, where the caller gave them, the node
    counts, the split gains and the node moments (the module note). The entry is taken out, read with no lock held
    and put back on every path (ensemble/forest_export_run.mojo THE LOCK)."""
    var id = handle - FOREST_ABS_HANDLE
    var registry = FOREST_ABS_EXPORTS.get_or_create_ptr()
    registry[].validate(id, trees, nodes, outputs)
    validate_forest_export_destinations(dst[0], dst[1], dst[2], dst[3], dst[4])
    var counts = forest_export_counts_address(dst)
    var gains = forest_export_gains_address(dst)
    var moments = forest_export_moments_address(dst)
    var missing = forest_export_missing_address(dst)
    var entry = registry[].take(id)
    _put[DType.int32](dst[0], entry.model.offsets)
    _put[DType.int32](dst[1], entry.model.colid)
    _put[DType.float32](dst[2], entry.model.quesval)
    _put[DType.int32](dst[3], entry.model.left)
    _put[DType.float32](dst[4], entry.model.leaves)
    if counts != 0:
        _put[DType.int32](counts, entry.model.counts)
    if gains != 0:
        _put[DType.uint64](gains, entry.model.gains)
    if moments != 0:
        _put[DType.float64](moments, entry.model.moments)
    if missing != 0:
        _put[DType.uint8](missing, entry.model.missing)  # (empty, so untouched, for a fit whose X held no NaN)
    registry[].put_back(id, entry^)


def forest_absolute_release(handle: Int) raises:
    """XF_EXPORT_RELEASE of a kept absolute-error fit."""
    FOREST_ABS_EXPORTS.get_or_create_ptr()[].release(handle - FOREST_ABS_HANDLE)
