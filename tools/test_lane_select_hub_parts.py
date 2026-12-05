#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The hub part load rule (lane py-algo-a2, 2026-11-28): tools/lane_select.py `_hub_part_table` charges a name
asked of a family door to the module the door's literal table maps it to, and nothing else of the table;
tools/release_families.py `hub_part_problems` refuses a listed part whose top level could run anything a lane
that does not use it computes with. Source reads only; nothing is imported from the package."""
import ast
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lane_select  # noqa: E402
import release_families  # noqa: E402

PKG = os.path.join("bindings", "mojolearn")
DOOR = os.path.join(PKG, "_expansion_linear.py")
RIDGE = os.path.join(PKG, "_linear_ridge.py")
SGD = os.path.join(PKG, "_linear_sgd.py")


class HubPartRule(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        os.chdir(os.path.dirname(HERE))
        lane_select.reset_caches()

    def tearDown(self):
        os.chdir(self.cwd)

    def test_the_door_table_is_read(self):
        loads = lane_select._hub_part_loads(DOOR)
        self.assertEqual(len(loads), 1)
        table = loads[0][1]
        self.assertEqual(table["RidgeCV"], "_linear_ridge")
        self.assertEqual(table["SGDClassifier"], "_linear_sgd")

    def test_a_name_asked_of_the_door_is_charged_to_its_module_only(self):
        edges = lane_select._region_import_edges(DOOR, {"RidgeCV"})
        self.assertEqual(edges.get(RIDGE), {"RidgeCV"})
        self.assertNotIn(SGD, edges)

    def test_the_door_reached_whole_charges_every_part_by_name(self):
        edges = lane_select._region_import_edges(DOOR, None)
        self.assertIn("RidgeCV", edges.get(RIDGE, set()))
        self.assertIn("SGDClassifier", edges.get(SGD, set()))

    def test_a_part_importing_its_door_back_asks_it_for_nothing(self):
        edges = lane_select._region_import_edges(RIDGE, {"RidgeCV"})
        self.assertEqual(edges.get(DOOR), set())
        self.assertEqual(lane_select._region_import_edges(DOOR, frozenset()).get(SGD), None)

    def test_a_door_seed_asked_by_name_starts_in_that_region(self):
        # lane untangle-loads (2026-12-02): a door the lane reaches as a seed by a name it binds charges that
        # name's part only, as a door reached by an import does; a door taken as a module object stays whole
        self.assertEqual(lane_select._hub_door_seed_names({DOOR: {"RidgeCV"}, RIDGE: {"RidgeCV"}}),
                         {DOOR: frozenset({"RidgeCV"})})
        self.assertEqual(lane_select._hub_door_seed_names({DOOR: None}), {})
        files = lane_select._region_closure({DOOR, RIDGE}, seed_names={DOOR: frozenset({"RidgeCV"})})
        self.assertIn(RIDGE, files)
        self.assertNotIn(SGD, files)
        self.assertIn(SGD, lane_select._region_closure({DOOR}))

    def test_the_whole_file_walk_and_the_edit_narrowing_see_every_part(self):
        self.assertIn(RIDGE, lane_select._python_imports(DOOR))
        self.assertIn(SGD, lane_select._python_imports(DOOR))
        self.assertEqual(lane_select._uses_of(DOOR, {RIDGE}, {"RidgeCV", "SGDClassifier"}), {"RidgeCV"})

    def test_a_table_that_is_not_a_literal_is_not_the_rule(self):
        call = ast.parse('_hub_parts.load(__name__, TABLE)').body[0].value
        self.assertIsNone(lane_select._hub_part_table(DOOR, call))
        call = ast.parse('_hub_parts.load(__name__, {"A": name})').body[0].value
        self.assertIsNone(lane_select._hub_part_table(DOOR, call))


class HubPartPremise(unittest.TestCase):
    def test_the_tree_keeps_the_premise(self):
        self.assertEqual(release_families.hub_part_problems(), [])

    def test_allowed_and_refused_statements(self):
        allowed = ('import os', 'from . import _expansion_linear', 'class A(B):\n    x = f()', 'def f():\n    g()',
                   '_T = ("a", 1)', '_K = dict(_KERNELS)', '_native_trees_bridge.register_meta(A, "ovr")',
                   '_N, _C = _native_family_bridge.connect("kernel")', '"""doc"""',
                   '@forest_estimator("classifier")\nclass A(B):\n    pass')
        refused = ('print(1)', '_X = compute()', 'for a in b:\n    pass', '@deco\nclass A:\n    pass',
                   'A.method = f', 'if x:\n    y()', 'class A(make()):\n    pass')
        for text in allowed:
            with self.subTest(text=text):
                self.assertIsNone(release_families._hub_part_statement(ast.parse(text).body[0]))
        for text in refused:
            with self.subTest(text=text):
                self.assertIsNotNone(release_families._hub_part_statement(ast.parse(text).body[0]))


if __name__ == "__main__":
    unittest.main()
