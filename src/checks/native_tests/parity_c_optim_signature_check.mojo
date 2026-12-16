# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Session.param_group_optimizer's signature at the core's boundary (lane checks-c, row 189 of test_nn_pg_boundary;
split out of checks/native_tests/parity_c_optim_suite.mojo `_check_signature` by lane w41-audit, 2026-12-12, when that
suite became the LINKED tests/native/parity_c_optim.mojo): no C entry lists a method's parameters, so this one case
reads the schema tables in place (core/member_schema_run.mojo `schema_method_find`; schema only: no state is made,
nothing of the member route is reached). Same assertions as the suite's case: the parameters start param_groups,
kind, lr and end clip_grad_norm, clip_grad_value; learning_rates, optimizer_state_dict and load_optimizer_state_dict
exist. Light: no state, no fit."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find


def test_param_group_optimizer_signature() raises:
    ref e = schema_estimator_ref(schema_find(String("Session")))[]
    var m = schema_method_find(e, String("param_group_optimizer"))
    require(m >= 0, "Session has no param_group_optimizer")
    var n = len(e.methods[m].params)
    require(n >= 5, "param_group_optimizer has fewer than five parameters")
    require(e.methods[m].params[0].name == "param_groups" and e.methods[m].params[1].name == "kind"
            and e.methods[m].params[2].name == "lr", "param_group_optimizer does not start (param_groups, kind, lr)")
    require(e.methods[m].params[n - 2].name == "clip_grad_norm" and e.methods[m].params[n - 1].name == "clip_grad_value",
            "param_group_optimizer does not end (clip_grad_norm, clip_grad_value)")
    var three: List[String] = ["learning_rates", "optimizer_state_dict", "load_optimizer_state_dict"]
    for i in range(3):  # small-loop(3 methods)
        require(schema_method_find(e, three[i]) >= 0, "Session has no " + three[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
