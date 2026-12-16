# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/nn_graph_layer_check_suite.mojo` as one TestSuite test: GCNConv, SAGEConv, MoEBlock and
Embedding constructed in core against the doors' draws and copies (lane nn-graph), and Embedding's forward into a
tensor of a host session against hand-derived rows (the CPU library's form of the session-tensor forward; a GPU
column's is checked by checks/native_tests/nn_graph_layer_device_check.mojo, lane core-asks):

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
        checks/native_tests/nn_graph_layer_check.mojo"""
from std.testing import TestSuite
from checks.native_tests.nn_graph_layer_check_suite import run_checks
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import Kw, pb_new, pb_free, pb_save, pb_load, pb_param
from core.member_schema_types import SCHEMA_VALUE_NONE


def test_nn_graph_layers() raises:
    run_checks()


def test_moe_model_file_keeps_numeric_mode_none() raises:
    """w49-native (wave49-core-causes entry 5; the identity.nn-ep-moe.model-file lane of job 0104): a deliver-form
    model file of a numeric_mode None MoEBlock(hidden_size=3, intermediate_size=4, num_experts=4, top_k=2) loads with
    numeric_mode None and its resave is as long as the first save (by hand: the same ZIP members, the None mark among
    them; before the fix the load took the run mode and the resave lacked the mark's 254 bytes). Fail-proof: drop
    `archive_load_mode_none` from core/archive_member_module.mojo `archive_load_module_deliver`."""
    var kw = Kw()
    kw.put_int(String("hidden_size"), 3)
    kw.put_int(String("intermediate_size"), 4)
    kw.put_int(String("num_experts"), 4)
    kw.put_int(String("top_k"), 2)
    var made = pb_new(String("MoEBlock"), kw)
    var loaded = 0
    try:
        var first = pb_save(made)
        loaded = pb_load(first)
        require(pb_param(loaded, String("numeric_mode")).kind == SCHEMA_VALUE_NONE,
                "MoEBlock loaded from its model file: numeric_mode is not None")
        var again = pb_save(loaded)
        require(len(again) == len(first), "MoEBlock resaved from its loaded state: " + String(len(again))
                + " bytes, the first save " + String(len(first)))
    finally:
        if loaded != 0:
            pb_free(loaded)
        pb_free(made)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
