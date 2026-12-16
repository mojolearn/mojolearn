# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sequence/seam_nn_sequential.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over
it by tools/ops/capi_split.py): the same names, each made through the unit that holds NnSequential (the nnlayer unit:
core/split_unit.mojo SPLIT_OP_SEAM; capi/split/unit_nnlayer.mojo answers with sequence/sequential_member.mojo's direct
call). Once per recipe / verify_recipe call; the recipe document crosses by address (the caller's JsonDoc, written in
place). Imports no Sequential and no autograd model."""
from core.native_json_value import JsonDoc
from core.device_route import DeviceRoute
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NNLAYER
from core.seam_ids_nnrt import SEAM_NN_SEQ_RECIPE_INTO, SEAM_NN_SEQ_RECIPE_LOAD, SEAM_NN_SEQ_FILE_REPORT
from core.model_verify_report import VerifyGiven


def seam_sequential_recipe_into(state: Int, mut doc: JsonDoc, node: Int) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=doc))]
    var ints: List[Int] = [state, node]
    _ = split_unit_seam(SPLIT_UNIT_NNLAYER, SEAM_NN_SEQ_RECIPE_INTO, addresses, ints^)
    _ = doc


def seam_sequential_recipe_load(state: Int, doc: JsonDoc, spec: Int) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=doc))]
    var ints: List[Int] = [state, spec]
    _ = split_unit_seam(SPLIT_UNIT_NNLAYER, SEAM_NN_SEQ_RECIPE_LOAD, addresses, ints^)
    _ = doc


def seam_sequential_file_report(
    route: DeviceRoute, path: String, sha256: String, nbytes: Int, execution_device: String, seed: Int,
    rows_asked: Int, id_range_asked: Int, graph_nodes_asked: Int, graph_edges_asked: Int, given: VerifyGiven,
) raises -> String:
    var report = String("")
    var addresses: List[Int] = [
        Int(UnsafePointer(to=route)), Int(UnsafePointer(to=path)), Int(UnsafePointer(to=sha256)),
        Int(UnsafePointer(to=execution_device)), Int(UnsafePointer(to=given)), Int(UnsafePointer(to=report)),
    ]
    var ints: List[Int] = [nbytes, seed, rows_asked, id_range_asked, graph_nodes_asked, graph_edges_asked]
    _ = split_unit_seam(SPLIT_UNIT_NNLAYER, SEAM_NN_SEQ_FILE_REPORT, addresses, ints^)
    _ = route
    _ = path
    _ = sha256
    _ = execution_device
    _ = given
    return report^
