# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECIPE TOOLS' CALLS INTO SEQUENTIAL (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): `recipe(...)` writes
a Sequential's layer table and compile options into a recipe (recipe/recipe_entry.mojo) and `verify_recipe(...)` sets
them on a Sequential made by name (recipe/recipe_run_entry.mojo), through the NnSequential member's own functions
(sequence/sequential_member.mojo `sequential_recipe_into` / `sequential_recipe_load`). In the single library these are
the direct calls, inlined (@always_inline: the same code, no call added). A split build stages
capi/split/front/sequence/seam_nn_sequential.mojo over this file: the same names, each made through the unit that holds
NnSequential (the nnlayer unit, SEAM_NN_SEQ_RECIPE_INTO / _LOAD), so the recipe unit compiles no Sequential and no
autograd model. COARSE: once per recipe call each (the layers loop runs inside, over the model's structure)."""
from core.native_json_value import JsonDoc
from core.device_route import DeviceRoute
from core.seam_ids_nnrt import SEAM_NN_SEQ_RECIPE_INTO  # (staged with the single form; the split form reads it)
from core.model_verify_report import VerifyGiven
from sequence.sequential_member import sequential_recipe_into, sequential_recipe_load, sequential_file_report


@always_inline
def seam_sequential_recipe_into(state: Int, mut doc: JsonDoc, node: Int) raises:
    """sequence/sequential_member.mojo `sequential_recipe_into` (once per recipe call)."""
    sequential_recipe_into(state, doc, node)


@always_inline
def seam_sequential_recipe_load(state: Int, doc: JsonDoc, spec: Int) raises:
    """sequence/sequential_member.mojo `sequential_recipe_load` (once per verify_recipe call)."""
    sequential_recipe_load(state, doc, spec)


@always_inline
def seam_sequential_file_report(
    route: DeviceRoute, path: String, sha256: String, nbytes: Int, execution_device: String, seed: Int,
    rows_asked: Int, id_range_asked: Int, graph_nodes_asked: Int, graph_edges_asked: Int, given: VerifyGiven,
) raises -> String:
    """sequence/sequential_member.mojo `sequential_file_report` (once per verify_model call of a Sequential file)."""
    return sequential_file_report(route, path, sha256, nbytes, execution_device, seed, rows_asked, id_range_asked,
                                  graph_nodes_asked, graph_edges_asked, given)
