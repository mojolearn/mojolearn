# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_trees_check.mojo, which compiled the
# whole member route in; the cases are native.lock_device_threads' over the built C library, same cases and assertions.
"""IsolationForest and ImportedTreeModel run on several threads at once with no process lock (lane lock-device,
2026-12-09: MEMBER_GIL_FREE; IsolationForest had no GIL bit, ImportedTreeModel was MEMBER_GIL_DOOR). IsolationForest
fit + score_samples (float32), ImportedTreeModel (a hand-written XGBoost model, checks/native_tests/parity_b_trees_suite
.mojo `_xgb`) made from its text and predicted: 8 units on two seeds across the host cores, each on its own state and
equal to the single-thread run (tests/native/lock_device_threads.mojo). The imported case drives the four glue
registries' locks (xtrees/tree_import_host.mojo on this column)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_OP_SCORE_SAMPLES, MEMBER_F32
from native.lock_device_threads import LockDeviceCase, lock_device_family_case, Y_NONE


def _xgb() -> String:
    return String(
        '{"learner":{"learner_model_param":{"base_score":"5E-1","num_class":"0","num_feature":"2"},'
        + '"objective":{"name":"binary:logistic"},"gradient_booster":{"name":"gbtree","model":{'
        + '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"2"},"tree_info":[0,0],"trees":['
        + '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[0,0,0],'
        + '"split_conditions":[5E-1,1E0,-1E0],"default_left":[1,0,0],"split_type":[0,0,0]},'
        + '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[1,0,0],'
        + '"split_conditions":[0E0,2.5E-1,-2.5E-1],"default_left":[0,0,0],"split_type":[0,0,0]}]}}},'
        + '"version":[2,0,3]}'
    )


def test_isolation_forest_threads() raises:
    var scenario = LockDeviceCase(String("IsolationForest"), MEMBER_OP_SCORE_SAMPLES, 1, MEMBER_F32, Y_NONE)
    scenario.int_param(String("n_estimators"), 10)
    scenario.int_param(String("random_state"), 0)
    lock_device_family_case(scenario)


def test_imported_tree_model_threads() raises:
    var scenario = LockDeviceCase(String("ImportedTreeModel"), MEMBER_OP_PREDICT, 1, MEMBER_F32, Y_NONE)
    scenario.text_param(String("model_str"), _xgb())
    scenario.features = 2
    scenario.fit = False
    lock_device_family_case(scenario)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
