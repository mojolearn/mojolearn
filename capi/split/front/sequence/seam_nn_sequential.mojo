# SPDX-License-Identifier: Apache-2.0
"""sequence/seam_nn_sequential.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over
it by tools/ops/capi_split.py): the same names, each made through the unit that holds NnSequential (the nnlayer unit:
core/split_unit.mojo SPLIT_OP_SEAM; capi/split/unit_nnlayer.mojo answers with sequence/sequential_member.mojo's direct
call). Once per recipe / verify_recipe call; the recipe document crosses by address (the caller's JsonDoc, written in
place). Imports no Sequential and no autograd model."""
from core.native_json_value import JsonDoc
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_NNLAYER
from autograd.seam_nnrt_ids import SEAM_NN_SEQ_RECIPE_INTO, SEAM_NN_SEQ_RECIPE_LOAD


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
