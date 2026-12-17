# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU saved-forest operations as typed native runs, and their one native
entry in the host table (lane calltable-host-misc, 2026-11-11).

Each `forest_host_<name>_run` is the body the Python export
`forest_host_<name>` of `bindings/_mojolearn_forest_host.mojo` ran, moved
here verbatim after its arguments were unpacked into plain words; the Python
export now only unpacks and calls it (it stays for the Python callers: the
host surface, the legacy reference tests and the identity tools). Native
callers in other extension modules (`bindings/host_tree_native.mojo`) reach
the same runs through `forest_host_entry_v1`, published at module init in
`core/host_entry_table.mojo` family `HOST_TABLE_FOREST_HOST`, with no Python
in between. HOST ONLY: nothing here imports the device side. No kernel, fold
order or route changed.

The runs are synchronous calls over caller-owned buffers; the vote and grove
bodies parallelize inside. The dispatch is a fixed comparison chain on
the operation code, no data work.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from ensemble.forest_host_groves import HostGroveForest, HostGroveRegistry
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32
from ensemble.host_entry_table import (
    HostEntryKey, host_table_publish, HOST_TABLE_FOREST_HOST, FOREST_HOST_ABI, FH_OP_COUNT,
    FH_RF_PREDICT_PROBA, FH_RF_PREDICT_REG, FH_ET_PREDICT, FH_GROVES_PREPARE, FH_GROVES_PREDICT,
    FH_GROVES_RELEASE,
)
from ensemble.mojolearn_forest_host_impl import forest_host_vote_into
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_words
from core.shared_slot import SharedSlot


comptime FAMILY_RF = 0
comptime FAMILY_ET = 1

# The host grove registries of the forest host binding, named apart from the
# rf and trees host families' ("MojolearnRFResidentForestHostV2",
# "MojolearnETResidentForestHostV2" in ensemble/forest_host_groves_run.mojo),
# so two host bindings loaded into one process never share a handle space.
# (Moved unchanged from bindings/_mojolearn_forest_host.mojo: same names,
# same layout, so the handle space is the one the Python exports used.)
comptime RF_GROVES = SharedSlot[HostGroveRegistry, "MojolearnForestHostRFGrovesV3", 3]
comptime ET_GROVES = SharedSlot[HostGroveRegistry, "MojolearnForestHostETGrovesV3", 3]
#: Rows per call, so `n_rows * n_cols` stays far from any Int edge.
comptime FOREST_HOST_MAX_ROWS = 1073741824


def forest_host_family(family: Int, entry: String) raises -> Int:
    if family != FAMILY_RF and family != FAMILY_ET:
        raise Error(entry + ": family must be 0 (RandomForest) or 1 (ExtraTrees)")
    return family


def forest_host_groves_prepare_run(addresses: List[Int], params: List[Int], family_word: Int) raises -> Int:
    """The host grove snapshot of a saved forest: the five model arrays
    copied and validated once, a handle back."""
    var entry = String("forest_host_groves_prepare")
    var family = forest_host_family(family_word, entry)
    if len(addresses) != 5 or len(params) != 4:
        raise Error(entry + ": expected 5 addresses and 4 params")
    var n_trees = params[0]
    var n_cols = params[1]
    var num_outputs = params[2]
    var n_nodes = params[3]
    if n_cols <= 0 or n_cols > FOREST_HOST_MAX_ROWS:
        raise Error(entry + ": n_cols must be in [1, 2^30]")
    if n_trees <= 0 or n_trees > 2147483646:
        raise Error(entry + ": n_trees must be in [1, 2^31 - 2]")
    if num_outputs <= 0 or n_nodes <= 0 or n_nodes > 2147483647 // num_outputs:
        raise Error(entry + ": num_outputs and n_nodes must be positive and n_nodes * num_outputs must fit int32")
    if n_nodes < n_trees:
        raise Error(entry + ": fewer nodes than trees")
    var offsets_p = i32_ptr(addresses[0])
    var colid_p = i32_ptr(addresses[1])
    var quesval_p = f32_ptr(addresses[2])
    var left_p = i32_ptr(addresses[3])
    var leaves_p = f32_ptr(addresses[4])
    if Int(offsets_p[0]) != 0 or Int(offsets_p[n_trees]) != n_nodes:
        raise Error(entry + ": tree_offsets must start at 0 and end at n_nodes")
    var offsets = read_i32(addresses[0], n_trees + 1)
    var columns = read_i32(addresses[1], n_nodes)
    var thresholds = read_f32(addresses[2], n_nodes)
    var left = read_i32(addresses[3], n_nodes)
    var leaves = read_f32(addresses[4], n_nodes * num_outputs)
    _ = colid_p
    _ = quesval_p
    _ = left_p
    _ = leaves_p
    var model = HostGroveForest(
        offsets^, columns^, thresholds^, left^, leaves^, n_cols, num_outputs
    )
    if family == FAMILY_RF:
        return RF_GROVES.get_or_create_ptr()[].prepare(model^)
    return ET_GROVES.get_or_create_ptr()[].prepare(model^)


def forest_host_groves_predict_run(handle: Int, x_addr: Int, out_addr: Int,
                                   params: List[Int], family_word: Int) raises -> Int:
    """The grove engine's answer for `n_rows` ROW-major rows: the divided
    fold, `n_rows * num_outputs` float32 into `out`. Returns the rows."""
    var entry = String("forest_host_groves_predict")
    var family = forest_host_family(family_word, entry)
    if len(params) != 3:
        raise Error(entry + ": expected 3 params [n_rows, n_cols, num_outputs]")
    var n_rows = params[0]
    var n_cols = params[1]
    var num_outputs = params[2]
    if n_rows <= 0 or n_rows > FOREST_HOST_MAX_ROWS:
        raise Error(entry + ": n_rows must be in [1, 2^30]")
    if n_cols <= 0 or n_cols > FOREST_HOST_MAX_ROWS or num_outputs <= 0:
        raise Error(entry + ": n_cols and num_outputs must be positive")
    if n_rows > 2147483647 // n_cols or n_rows > 2147483647 // num_outputs:
        raise Error(entry + ": n_rows * n_cols and n_rows * num_outputs must fit int32")
    var xp = f32_ptr(x_addr)
    var op = f32_ptr(out_addr)
    var id = handle
    var state = RF_GROVES.get_or_create_ptr()
    if family == FAMILY_ET:
        state = ET_GROVES.get_or_create_ptr()
    # held for this walk (the registry's lock word covers the lookup only)
    var lease = state[].lease(id)
    if not lease:
        raise Error(entry + ": unknown or released host grove forest handle")
    if family == FAMILY_RF:
        lease.value()[].predict_into[True](xp, op, n_rows, n_cols, num_outputs)
    else:
        lease.value()[].predict_into[False](xp, op, n_rows, n_cols, num_outputs)
    return n_rows


def forest_host_groves_release_run(handle: Int, family_word: Int) raises:
    var family = forest_host_family(family_word, String("forest_host_groves_release"))
    if family == FAMILY_RF:
        RF_GROVES.get_or_create_ptr()[].release(handle)
    else:
        ET_GROVES.get_or_create_ptr()[].release(handle)


def forest_host_predict_run(addresses: List[Int], params: List[Int], family: Int, entry: String) raises -> Int:
    """The sequential vote of the three predict exports (no GIL needed)."""
    if len(addresses) != 7 or len(params) != 5:
        raise Error(entry + ": expected 7 addresses and 5 params")
    var n_rows = params[0]
    var n_cols = params[1]
    var n_trees = params[2]
    var num_outputs = params[3]
    var n_nodes = params[4]
    if n_rows <= 0 or n_rows > FOREST_HOST_MAX_ROWS:
        raise Error(entry + ": n_rows must be in [1, 2^30]")
    if n_cols <= 0 or n_cols > FOREST_HOST_MAX_ROWS:
        raise Error(entry + ": n_cols must be in [1, 2^30]")
    if n_trees <= 0 or n_trees > 2147483646:
        raise Error(entry + ": n_trees must be in [1, 2^31 - 2]")
    if num_outputs <= 0 or n_nodes <= 0 or n_nodes > 2147483647 // num_outputs:
        raise Error(entry + ": num_outputs and n_nodes must be positive and n_nodes * num_outputs must fit int32")
    if n_nodes < n_trees:
        raise Error(entry + ": fewer nodes than trees")
    var offsets_p = i32_ptr(addresses[0])
    var colid_p = i32_ptr(addresses[1])
    var quesval_p = f32_ptr(addresses[2])
    var left_p = i32_ptr(addresses[3])
    var leaves_p = f32_ptr(addresses[4])
    var x_addr = addresses[5]
    var op = f32_ptr(addresses[6])
    if Int(offsets_p[0]) != 0 or Int(offsets_p[n_trees]) != n_nodes:
        raise Error(entry + ": tree_offsets must start at 0 and end at n_nodes")
    var rows = read_f32(x_addr, n_rows * n_cols)
    forest_host_vote_into(
        family == FAMILY_RF, rows, offsets_p, colid_p, quesval_p, left_p,
        leaves_p, op, n_rows, n_cols, n_trees, num_outputs, n_nodes,
    )
    return n_rows


def forest_host_rf_predict_proba_run(addresses: List[Int], params: List[Int]) raises -> Int:
    """`rf_predict_proba`'s answer on the host: the divided vote, `num_outputs >= 2`."""
    if len(params) < 4:
        raise Error("IndexError: list index out of range")
    if params[3] < 2:
        raise Error("forest_host_rf_predict_proba: num_outputs must be >= 2")
    return forest_host_predict_run(addresses, params, FAMILY_RF, "forest_host_rf_predict_proba")


def forest_host_rf_predict_reg_run(addresses: List[Int], params: List[Int]) raises -> Int:
    """`rf_predict_reg`'s answer on the host: the one-output vote, `num_outputs == 1`."""
    if len(params) < 4:
        raise Error("IndexError: list index out of range")
    if params[3] != 1:
        raise Error("forest_host_rf_predict_reg: num_outputs must be 1")
    return forest_host_predict_run(addresses, params, FAMILY_RF, "forest_host_rf_predict_reg")


def forest_host_et_predict_run(addresses: List[Int], params: List[Int]) raises -> Int:
    """`et_predict`'s answer on the host: the divided vote for classifier and
    regressor alike, `num_outputs >= 1`."""
    return forest_host_predict_run(addresses, params, FAMILY_ET, "forest_host_et_predict")


def forest_host_dispatch(operation: Int, addresses: List[Int], words: List[Int]) raises -> Int:
    """One host table operation over unpacked words (layouts in
    core/host_entry_table.mojo)."""
    if operation == FH_RF_PREDICT_PROBA:
        return forest_host_rf_predict_proba_run(addresses, words)
    if operation == FH_RF_PREDICT_REG:
        return forest_host_rf_predict_reg_run(addresses, words)
    if operation == FH_ET_PREDICT:
        return forest_host_et_predict_run(addresses, words)
    if operation == FH_GROVES_PREPARE:
        if len(words) != 5:
            raise Error("forest_host_groves_prepare: expected 4 params and the family word")
        var params: List[Int] = [words[0], words[1], words[2], words[3]]
        return forest_host_groves_prepare_run(addresses, params, words[4])
    if operation == FH_GROVES_PREDICT:
        if len(addresses) != 2 or len(words) != 5:
            raise Error("forest_host_groves_predict: expected 2 addresses, the handle, 3 params and the family word")
        var params: List[Int] = [words[1], words[2], words[3]]
        return forest_host_groves_predict_run(words[0], addresses[0], addresses[1], params, words[4])
    if operation == FH_GROVES_RELEASE:
        if len(addresses) != 0 or len(words) != 2:
            raise Error("forest_host_groves_release: expected the handle and the family word")
        forest_host_groves_release_run(words[0], words[1])
        return 0
    # operations 5, 6 and 7 (the GBDT CTR expansion, raw predict and sigmoid pair) are unused and refused here
    raise Error("forest host entry: unknown operation " + String(operation))


def forest_host_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The forest host entry of the host table (`FOREST_HOST_ABI`): addresses
    span aa[0:na], Int words pp[0:np], Float64 words ff[0:nf] (read by no
    operation now; the span stays in the C signature). Writes the run's count
    or handle to result; a refusal goes to sink."""
    try:
        if operation < 0 or operation >= FH_OP_COUNT:
            raise Error("forest host entry: unknown operation " + String(operation))
        if na < 0 or np < 0 or nf < 0 or not result:
            raise Error("forest host entry: invalid request spans")
        var addresses = native_descriptor_words(aa, na)
        var words = native_descriptor_words(pp, np)
        if nf > 0 and not ff:
            raise Error("forest host entry: null request span")
        var value = forest_host_dispatch(operation, addresses, words)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct ForestHostEntryOwner(Defaultable, Movable):
    """The image-lifetime publisher word of the forest host table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _ENTRY_OWNER_NAME = "MojolearnForestHostEntryOwnerV1"
comptime FOREST_HOST_ENTRY_OWNER = SharedSlot[ForestHostEntryOwner, _ENTRY_OWNER_NAME]


def publish_forest_host_entries() raises:
    """Publish this image's forest host entry at module init
    (`_mojolearn_forest_host`). A repeated init publishes the same pointer;
    a second image with the same tier and another pointer refuses
    (core/entry_table.mojo)."""
    var owner = FOREST_HOST_ENTRY_OWNER.get_or_create_ptr()
    var key = HostEntryKey(Int(GLOBAL_NUMERIC_MODE), 0)
    host_table_publish[HOST_TABLE_FOREST_HOST](key, Int(owner),
        [String(FOREST_HOST_ABI)], [FH_OP_COUNT], [forest_host_entry_v1])
