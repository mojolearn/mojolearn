# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu release
"""Real XGBoost, LightGBM and CatBoost model files imported through the C functions and compared with their own
libraries' stored margins, at the release tier only: the standalone wrapper of tests/native/release_tree_import.mojo
(its module note names what is asserted and where the files come from)."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`
from native.release_tree_import import check_upstream_model


def test_xgboost() raises:
    check_upstream_model(String("xgboost"))


def test_lightgbm() raises:
    check_upstream_model(String("lightgbm"))


def test_catboost() raises:
    check_upstream_model(String("catboost"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
